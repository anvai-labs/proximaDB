// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Transport wrapper for a PostgreSQL wire-protocol connection that starts in
//! plaintext TCP and upgrades in place to `tokio-rustls` upon `SSLRequest`.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;

/// Per-connection pgwire transport stream.
///
/// Every pgwire connection begins as [`PgStream::Plain`]. If the client sends
/// `SSLRequest` and the server has a TLS acceptor configured, the server
/// answers `'S'`, temporarily replaces the field with [`PgStream::Upgrading`],
/// runs the TLS handshake over the underlying `TcpStream`, and stores
/// [`PgStream::Tls`].
pub(crate) enum PgStream {
    Plain(TcpStream),
    Tls(Box<tokio_rustls::server::TlsStream<TcpStream>>),
    /// Transient sentinel while upgrading `Plain(TcpStream)` to `Tls(...)`.
    /// Polling any I/O operation in this state fails closed with `BrokenPipe`.
    Upgrading,
}

impl PgStream {
    /// Returns `true` once the connection has completed the `SSLRequest` TLS
    /// handshake and is communicating over encrypted TLS.
    pub(crate) fn is_tls(&self) -> bool {
        matches!(self, Self::Tls(_))
    }

    /// Borrow the underlying `TcpStream` (for readiness checks such as peer
    /// disconnect detection) without consuming any bytes from the TLS session.
    pub(crate) fn tcp_ref(&self) -> Option<&TcpStream> {
        match self {
            Self::Plain(tcp) => Some(tcp),
            Self::Tls(tls) => Some(tls.get_ref().0),
            Self::Upgrading => None,
        }
    }

    /// Safely extract the plaintext `TcpStream` to begin a TLS handshake,
    /// leaving [`PgStream::Upgrading`] in its place.
    ///
    /// Fails closed if the stream is already upgraded to TLS or already in the
    /// transient upgrading state.
    pub(crate) fn take_plain(&mut self) -> io::Result<TcpStream> {
        match std::mem::replace(self, Self::Upgrading) {
            Self::Plain(tcp) => Ok(tcp),
            Self::Tls(tls) => {
                *self = Self::Tls(tls);
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "pgwire stream is already upgraded to TLS",
                ))
            }
            Self::Upgrading => Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "pgwire stream is in transient upgrading state",
            )),
        }
    }
}

impl AsyncRead for PgStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match &mut *self {
            Self::Plain(tcp) => Pin::new(tcp).poll_read(cx, buf),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_read(cx, buf),
            Self::Upgrading => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "pgwire stream unavailable during TLS upgrade",
            ))),
        }
    }
}

impl AsyncWrite for PgStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match &mut *self {
            Self::Plain(tcp) => Pin::new(tcp).poll_write(cx, buf),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_write(cx, buf),
            Self::Upgrading => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "pgwire stream unavailable during TLS upgrade",
            ))),
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match &mut *self {
            Self::Plain(tcp) => Pin::new(tcp).poll_flush(cx),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_flush(cx),
            Self::Upgrading => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "pgwire stream unavailable during TLS upgrade",
            ))),
        }
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match &mut *self {
            Self::Plain(tcp) => Pin::new(tcp).poll_shutdown(cx),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_shutdown(cx),
            Self::Upgrading => Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "pgwire stream unavailable during TLS upgrade",
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn upgrading_state_fails_closed_with_broken_pipe() {
        let mut stream = PgStream::Upgrading;
        assert!(!stream.is_tls());
        assert!(stream.tcp_ref().is_none());

        let mut buf = [0u8; 4];
        let read_err = stream
            .read(&mut buf)
            .await
            .expect_err("read on Upgrading must fail");
        assert_eq!(read_err.kind(), io::ErrorKind::BrokenPipe);

        let write_err = stream
            .write(b"ping")
            .await
            .expect_err("write on Upgrading must fail");
        assert_eq!(write_err.kind(), io::ErrorKind::BrokenPipe);

        let flush_err = stream
            .flush()
            .await
            .expect_err("flush on Upgrading must fail");
        assert_eq!(flush_err.kind(), io::ErrorKind::BrokenPipe);

        let shutdown_err = stream
            .shutdown()
            .await
            .expect_err("shutdown on Upgrading must fail");
        assert_eq!(shutdown_err.kind(), io::ErrorKind::BrokenPipe);

        let take_err = stream
            .take_plain()
            .expect_err("take_plain on Upgrading must fail");
        assert_eq!(take_err.kind(), io::ErrorKind::BrokenPipe);
    }

    #[tokio::test]
    async fn plain_stream_take_plain_transitions_to_upgrading() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let _client = TcpStream::connect(addr).await.expect("connect");
        let (server_tcp, _) = listener.accept().await.expect("accept");

        let mut stream = PgStream::Plain(server_tcp);
        assert!(!stream.is_tls());
        assert!(stream.tcp_ref().is_some());

        let taken = stream.take_plain().expect("take_plain from Plain");
        assert!(taken.peer_addr().is_ok());
        assert!(stream.tcp_ref().is_none());
        assert_eq!(
            stream
                .take_plain()
                .expect_err("second take_plain must fail")
                .kind(),
            io::ErrorKind::BrokenPipe
        );
    }
}
