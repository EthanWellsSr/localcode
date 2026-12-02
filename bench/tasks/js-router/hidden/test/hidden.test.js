import { test } from "node:test";
import assert from "node:assert/strict";
import { Router } from "../src/router.js";

test("params", () => {
  const r = new Router().get("/users/:id/posts/:postId", (req) => req.params);
  const res = r.dispatch({ method: "GET", path: "/users/7/posts/abc" });
  assert.equal(res.status, 200);
  assert.deepEqual(res.body, { id: "7", postId: "abc" });
  assert.equal(r.dispatch({ method: "GET", path: "/users/7/posts" }).status, 404);
  assert.equal(r.dispatch({ method: "GET", path: "/users//posts/x" }).status, 404);
});

test("static params empty", () => {
  const r = new Router().get("/a", (req) => req.params);
  assert.deepEqual(r.dispatch({ method: "GET", path: "/a" }).body, {});
});

test("405 with allow", () => {
  const r = new Router().get("/items/:id", () => "x").post("/items/:id", () => "y").get("/other", () => "z");
  const res = r.dispatch({ method: "DELETE", path: "/items/3" });
  assert.equal(res.status, 405);
  assert.equal(res.headers.Allow, "GET, POST");
  assert.equal(res.body, "Method Not Allowed");
  assert.equal(r.dispatch({ method: "DELETE", path: "/missing" }).status, 404);
});
