import { test } from "node:test";
import assert from "node:assert/strict";
import { Router } from "../src/router.js";

test("static routes", () => {
  const r = new Router().get("/health", () => "ok");
  assert.deepEqual(r.dispatch({ method: "GET", path: "/health/" }), { status: 200, headers: {}, body: "ok" });
  assert.equal(r.dispatch({ method: "GET", path: "/nope" }).status, 404);
});
