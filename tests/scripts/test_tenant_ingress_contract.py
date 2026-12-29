"""A missing tenant mode at any listener must fail the ingress guard."""

import contextlib
import io
import unittest
from unittest.mock import patch

from scripts import check_tenant_ingress_contract as guard


class TenantIngressTest(unittest.TestCase):
    def test_each_listener_uses_tenant_mode(self):
        path = "src/network/multi_server.rs"
        read = guard.read
        source = read(path)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.main(), 0)
        for call in (
            "self.spawn_flight(",
            "self.spawn_postgres_server(",
            ".with_tenant_deployment_mode(",
        ):
            pieces = source.split(call)
            self.assertGreater(len(pieces), 1)
            for i in range(1, len(pieces)):
                changed = call.join(pieces[:i]) + "disabled(" + call.join(pieces[i:])

                def mutated(name, changed=changed):
                    return changed if name == path else read(name)

                with self.subTest(call=call, occurrence=i), patch.object(guard, "read", mutated):
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(guard.main(), 1)
