/**
 * ProximaDB TypeScript SDK - Search Builder
 *
 * Provides a fluent API for building and executing vector similarity searches.
 *
 * Copyright 2025 ProximaDB Contributors
 * Licensed under the Apache License, Version 2.0
 */

import type {
  Filter,
  SearchResult,
  JsonValue,
  Metadata,
  SearchResultIterator,
} from "./types";
import { SearchMode } from "./types";
import { FilterBuilder, filterToTypedFilters } from "./filter";
import type { TypedFilterWire } from "./filter";

/**
 * Internal search request structure
 */
interface SearchRequest {
  vector: number[];
  top_k: number;
  filters?: TypedFilterWire[];
  nprobe?: number;
  include_vector: boolean;
  include_text: boolean;
}

/** A result as the search route sends it. */
interface WireSearchResult {
  id: string;
  score: number;
  props?: Record<string, unknown>;
  vector?: number[];
}

/**
 * The value of a typed cell, `{"type": …, "value": …}`, or the value itself
 * when it is not one. An `array` cell holds a list of cells and a `map` or
 * `struct` cell holds cells by key; those are unwrapped too. Any other cell's
 * value is taken as it is, so a `json` value that happens to have the keys
 * `type` and `value` stays whole.
 */
function unwrapCell(cell: unknown): unknown {
  if (
    typeof cell !== "object" ||
    cell === null ||
    Array.isArray(cell) ||
    Object.keys(cell).length !== 2 ||
    !("type" in cell) ||
    !("value" in cell)
  ) {
    return cell;
  }
  const { type, value } = cell as { type: unknown; value: unknown };
  if (type === "array" && Array.isArray(value)) {
    return value.map(unwrapCell);
  }
  if (
    (type === "map" || type === "struct") &&
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  ) {
    return Object.fromEntries(
      Object.entries(value).map(([k, v]) => [k, unwrapCell(v)]),
    );
  }
  return value;
}

/** The route sends each field as a typed cell. Metadata holds plain values. */
function unwrapProps(
  props: Record<string, unknown> | undefined,
): Metadata | undefined {
  if (props === undefined || props === null) {
    return undefined;
  }
  return Object.fromEntries(
    Object.entries(props).map(([key, cell]) => [key, unwrapCell(cell)]),
  ) as Metadata;
}

/**
 * HTTP client interface for search operations
 */
export interface SearchHttpClient {
  post<T>(url: string, body: unknown): Promise<T>;
  url(): string;
  /**
   * Typed transport for vector search (TD-126 Phase 4). Routes through the
   * generated REST client (POST /api/v2/collections/{collection_id}/search).
   */
  searchRecordsRequest(
    collectionId: string,
    body: Record<string, unknown>,
  ): Promise<unknown>;
}

/**
 * Builder for search queries with fluent API
 */
export class SearchBuilder {
  private client: SearchHttpClient;
  private collectionName: string;
  private queryVector: number[] | null = null;
  private k: number = 10;
  private filterObj: Filter | null = null;
  private filterBuilder: FilterBuilder | null = null;
  private searchMode: SearchMode = SearchMode.Exact;
  private nprobeValue: number | null = null;
  private includeVectorsFlag: boolean = false;
  private minScoreValue: number | null = null;

  constructor(client: SearchHttpClient, collection: string) {
    this.client = client;
    this.collectionName = collection;
  }

  /**
   * Set the query vector
   */
  vector(vec: number[]): SearchBuilder {
    this.queryVector = vec;
    return this;
  }

  /**
   * Set the number of results to return
   */
  topK(k: number): SearchBuilder {
    this.k = k;
    return this;
  }

  /**
   * Alias for topK
   */
  limit(k: number): SearchBuilder {
    return this.topK(k);
  }

  /**
   * Filter expression strings are not supported: the search route takes a
   * typed list, not an expression. Use `withFilter` or the `filterEq`-style
   * methods. This throws, because a string the server ignores would return
   * unfiltered rows.
   */
  filter(_filterStr: string): SearchBuilder {
    throw new Error(
      "search filter: expression strings are not supported by the REST search route; use withFilter() or filterEq()/filterGt()/...",
    );
  }

  /**
   * Apply a pre-built filter
   */
  withFilter(filterObj: Filter): SearchBuilder {
    this.filterObj = filterObj;
    return this;
  }

  /**
   * Set the search mode
   */
  mode(searchMode: SearchMode): SearchBuilder {
    this.searchMode = searchMode;
    return this;
  }

  /**
   * Kept for source compatibility: the search route has no key for it, so
   * this sends nothing.
   */
  exact(): SearchBuilder {
    this.searchMode = SearchMode.Exact;
    return this;
  }

  /**
   * Kept for source compatibility: without an nprobe this sends nothing.
   */
  approximate(): SearchBuilder {
    this.searchMode = SearchMode.Approximate;
    return this;
  }

  /**
   * Use approximate search with specific nprobe value
   */
  approximateWithNprobe(nprobe: number): SearchBuilder {
    this.searchMode = SearchMode.Approximate;
    this.nprobeValue = nprobe;
    return this;
  }

  /**
   * Use adaptive search mode. The search route has no threshold parameter, so
   * the threshold is not sent: the server chooses the route.
   */
  adaptive(_threshold: number): SearchBuilder {
    this.searchMode = SearchMode.Adaptive;
    return this;
  }

  /**
   * Include vectors in results
   */
  includeVectors(include: boolean = true): SearchBuilder {
    this.includeVectorsFlag = include;
    return this;
  }

  /**
   * Kept for source compatibility: results always carry their fields, and
   * this sends nothing.
   */
  includeMetadata(_include: boolean = true): SearchBuilder {
    return this;
  }

  /**
   * Set minimum score threshold
   */
  minScore(score: number): SearchBuilder {
    this.minScoreValue = score;
    return this;
  }

  /**
   * The search route has no per-request timeout parameter; the client's own
   * request timeout applies. Kept for source compatibility; it sends nothing.
   */
  timeoutMs(_timeout: number): SearchBuilder {
    return this;
  }

  /**
   * See `timeoutMs`.
   */
  timeoutSecs(_secs: number): SearchBuilder {
    return this;
  }

  // =========================================================================
  // Inline filter methods for convenience
  // =========================================================================

  /**
   * Add an equality filter condition
   */
  filterEq(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.eq(field, value);
    return this;
  }

  /**
   * Add a not-equal filter condition
   */
  filterNe(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.ne(field, value);
    return this;
  }

  /**
   * Add a greater-than filter condition
   */
  filterGt(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.gt(field, value);
    return this;
  }

  /**
   * Add a greater-than-or-equal filter condition
   */
  filterGte(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.gte(field, value);
    return this;
  }

  /**
   * Add a less-than filter condition
   */
  filterLt(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.lt(field, value);
    return this;
  }

  /**
   * Add a less-than-or-equal filter condition
   */
  filterLte(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.lte(field, value);
    return this;
  }

  /**
   * Add a range filter condition (inclusive)
   */
  filterRange(field: string, min: JsonValue, max: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.range(field, min, max);
    return this;
  }

  /**
   * Add an IN filter condition
   */
  filterIn(field: string, values: JsonValue[]): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.inList(field, values);
    return this;
  }

  /**
   * Add a contains filter condition
   */
  filterContains(field: string, value: JsonValue): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.contains(field, value);
    return this;
  }

  /**
   * Add an exists filter condition. The REST search route has no such
   * operator: `execute` refuses a search that carries one.
   */
  filterExists(field: string): SearchBuilder {
    this.ensureFilterBuilder();
    this.filterBuilder = this.filterBuilder!.exists(field);
    return this;
  }

  private ensureFilterBuilder(): void {
    if (this.filterBuilder === null) {
      this.filterBuilder = FilterBuilder.new();
    }
  }

  private buildFilters(): TypedFilterWire[] | undefined {
    const out: TypedFilterWire[] = [];
    if (this.filterObj !== null) {
      out.push(...filterToTypedFilters(this.filterObj));
    }
    if (this.filterBuilder !== null) {
      out.push(...filterToTypedFilters(this.filterBuilder.build()));
    }
    return out.length > 0 ? out : undefined;
  }

  /**
   * The route has one mode parameter: `nprobe`, which selects the approximate
   * cascade with that many cells. Every other mode is the server's choice.
   */
  private buildNprobe(): number | undefined {
    if (
      this.searchMode === SearchMode.Approximate &&
      this.nprobeValue !== null
    ) {
      return this.nprobeValue;
    }
    return undefined;
  }

  /**
   * Execute the search query
   */
  async execute(): Promise<SearchResult[]> {
    if (this.queryVector === null) {
      throw new Error("Query vector is required");
    }

    if (this.k <= 0 || this.k > 10000) {
      throw new Error("topK must be between 1 and 10000");
    }

    const request: SearchRequest = {
      vector: this.queryVector,
      top_k: this.k,
      filters: this.buildFilters(),
      nprobe: this.buildNprobe(),
      include_vector: this.includeVectorsFlag,
      include_text: false,
    };

    const response = (await this.client.searchRecordsRequest(
      this.collectionName,
      request as unknown as Record<string, unknown>,
    )) as { results: WireSearchResult[] };

    let results: SearchResult[] = response.results.map((r) => ({
      id: r.id,
      score: r.score,
      metadata: unwrapProps(r.props),
      vector: r.vector,
    }));

    // Apply min_score filter if set
    if (this.minScoreValue !== null) {
      results = results.filter((r) => r.score >= this.minScoreValue!);
    }

    return results;
  }

  /**
   * Execute the search and return a streaming iterator
   */
  async *stream(): AsyncGenerator<SearchResult, void, unknown> {
    const results = await this.execute();
    for (const result of results) {
      yield result;
    }
  }

  /**
   * Create an async iterator for streaming results
   */
  async iterate(): Promise<SearchResultIterator> {
    const results = await this.execute();
    let index = 0;
    const total = results.length;

    const iterator: SearchResultIterator = {
      [Symbol.asyncIterator](): AsyncIterableIterator<SearchResult> {
        return iterator;
      },
      async next(): Promise<IteratorResult<SearchResult>> {
        if (index < results.length) {
          return { value: results[index++]!, done: false };
        }
        return { value: undefined as unknown as SearchResult, done: true };
      },
      getTotal(): number {
        return total;
      },
      isComplete(): boolean {
        return index >= results.length;
      },
    };

    return iterator;
  }
}

/**
 * Create a new search builder
 */
export function createSearchBuilder(
  client: SearchHttpClient,
  collection: string
): SearchBuilder {
  return new SearchBuilder(client, collection);
}
