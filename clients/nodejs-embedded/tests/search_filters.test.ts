/**
 * The search builder must send what the search route reads.
 *
 * Before these tests the builder sent `filter` (an expression string),
 * `searchMode` and `timeoutMs`. The route knows none of them and ignored
 * them, so a filtered search returned unfiltered rows.
 */
import { describe, expect, it } from "vitest";
import * as fs from "node:fs";
import * as path from "node:path";
import * as YAML from "yaml";
import { SearchBuilder } from "../src/search";
import type { SearchHttpClient } from "../src/search";
import { FilterBuilder, andFilters, eq } from "../src/filter";
import type { Filter } from "../src/types";

type AnyObj = Record<string, unknown>;

const SPEC = YAML.parse(
  fs.readFileSync(
    path.resolve(__dirname, "..", "..", "..", "docs", "openapi", "proximadb-openapi.yaml"),
    "utf-8",
  ),
) as AnyObj;

function specSearchRequestKeys(): Set<string> {
  const schemas = (SPEC.components as AnyObj).schemas as AnyObj;
  const req = schemas.TypedSearchRequest as AnyObj;
  return new Set(Object.keys(req.properties as AnyObj));
}

function capturing(results: unknown[] = []): {
  client: SearchHttpClient;
  bodies: AnyObj[];
} {
  const bodies: AnyObj[] = [];
  const client: SearchHttpClient = {
    post: async <T>(): Promise<T> => {
      throw new Error("search must use the generated transport");
    },
    url: () => "http://unused",
    searchRecordsRequest: async (_collection, body) => {
      // What reaches the wire: JSON drops undefined members.
      bodies.push(JSON.parse(JSON.stringify(body)) as AnyObj);
      return { results };
    },
  };
  return { client, bodies };
}

describe("search request body", () => {
  it("sends only keys the spec's TypedSearchRequest declares", async () => {
    const { client, bodies } = capturing();
    await new SearchBuilder(client, "c")
      .vector([0.1, 0.2])
      .topK(3)
      .approximateWithNprobe(8)
      .timeoutMs(500)
      .filterEq("tag", "a")
      .execute();

    const allowed = specSearchRequestKeys();
    expect(allowed.has("filters")).toBe(true);
    for (const key of Object.keys(bodies[0]!)) {
      expect(allowed.has(key), `off-spec key '${key}'`).toBe(true);
    }
    expect(bodies[0]!.nprobe).toBe(8);
  });

  it("sends builder filters as the typed list", async () => {
    const { client, bodies } = capturing();
    await new SearchBuilder(client, "c")
      .vector([0.1])
      .filterEq("tag", "a")
      .filterNe("n", 2)
      .filterRange("price", 1, 9)
      .filterIn("kind", ["x", "y"])
      .execute();

    expect(bodies[0]!.filters).toEqual([
      { field: "tag", op: "eq", value: "a" },
      { field: "n", op: "neq", value: 2 },
      { field: "price", op: "gte", value: 1 },
      { field: "price", op: "lte", value: 9 },
      { field: "kind", op: "in", value: ["x", "y"] },
    ]);
  });

  it("sends a pre-built filter, nested AND groups included", async () => {
    const { client, bodies } = capturing();
    const filter = FilterBuilder.new()
      .eq("a", 1)
      .group((g) => g.startsWith("s", "pre").endsWith("s", "fix"))
      .build();
    await new SearchBuilder(client, "c").vector([0.1]).withFilter(filter).execute();

    expect(bodies[0]!.filters).toEqual([
      { field: "a", op: "eq", value: 1 },
      { field: "s", op: "starts_with", value: "pre" },
      { field: "s", op: "ends_with", value: "fix" },
    ]);
  });

  it("omits filters when none was set", async () => {
    const { client, bodies } = capturing();
    await new SearchBuilder(client, "c").vector([0.1]).execute();
    expect("filters" in bodies[0]!).toBe(false);
  });
});

describe("filters the route cannot express are refused, and nothing is sent", () => {
  const cases: Array<[string, (b: SearchBuilder) => SearchBuilder]> = [
    ["an OR group", (b) => b.withFilter(FilterBuilder.new().eq("a", 1).or().eq("b", 2).build())],
    ["a nested OR group", (b) =>
      b.withFilter(
        FilterBuilder.new().eq("a", 1).group((g) => g.eq("b", 2).or().eq("c", 3)).build(),
      )],
    // `(a OR b) AND c` must not be sent as `a AND b AND c`.
    ["an OR filter combined with andFilters", (b) =>
      b.withFilter(
        andFilters([FilterBuilder.new().eq("a", 1).or().eq("b", 2).build(), eq("c", 3)]),
      )],
    ["not_in", (b) => b.withFilter(FilterBuilder.new().notIn("a", [1]).build())],
    ["exists", (b) => b.filterExists("a")],
    ["is_null", (b) => b.withFilter(FilterBuilder.new().isNull("a").build())],
  ];
  for (const [name, apply] of cases) {
    it(name, async () => {
      const { client, bodies } = capturing();
      const builder = apply(new SearchBuilder(client, "c").vector([0.1]));
      await expect(builder.execute()).rejects.toThrow(/not supported by the REST search route/);
      expect(bodies.length).toBe(0);
    });
  }

  it("an entry that is neither a condition nor a group", async () => {
    const { client, bodies } = capturing();
    const malformed = {
      operator: "and",
      conditions: [{ field: "x", op: "eq", value: 1 }],
    } as unknown as Filter;
    await expect(
      new SearchBuilder(client, "c").vector([0.1]).withFilter(malformed).execute(),
    ).rejects.toThrow(/neither a condition nor a group/);
    expect(bodies.length).toBe(0);
  });

  it("an expression string", () => {
    const { client } = capturing();
    expect(() => new SearchBuilder(client, "c").filter("a = 1")).toThrow(
      /expression strings are not supported/,
    );
  });
});

describe("search results", () => {
  it("reads the route's `props` into metadata", async () => {
    const { client } = capturing([
      {
        id: "r1",
        score: 0.5,
        // The wire shape: each field is a typed cell.
        props: {
          tag: { type: "string", value: "a" },
          n: { type: "int", value: 2 },
          tags: {
            type: "array",
            value: [
              { type: "string", value: "x" },
              { type: "string", value: "y" },
            ],
          },
          dims: { type: "struct", value: { w: { type: "int64", value: 3 } } },
          doc: { type: "jsonb", value: { type: "t", value: 1 } },
        },
        vector: [1, 2],
      },
    ]);
    const out = await new SearchBuilder(client, "c").vector([0.1]).execute();
    expect(out).toEqual([
      { id: "r1", score: 0.5, metadata: {
          tag: "a",
          n: 2,
          tags: ["x", "y"],
          dims: { w: 3 },
          // A json value keeps its own `type` and `value` keys.
          doc: { type: "t", value: 1 },
        },
        vector: [1, 2],
      },
    ]);
  });
});
