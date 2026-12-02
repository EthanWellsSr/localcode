export class Router {
  constructor() {
    this.routes = [];
  }

  add(method, path, handler) {
    this.routes.push({ method: method.toUpperCase(), path, handler, parts: normalize(path).split("/") });
    return this;
  }

  get(path, handler) {
    return this.add("GET", path, handler);
  }

  post(path, handler) {
    return this.add("POST", path, handler);
  }

  dispatch(req) {
    const parts = normalize(req.path).split("/");
    const allowed = [];
    for (const route of this.routes) {
      const params = match(route.parts, parts);
      if (!params) continue;
      if (route.method === req.method.toUpperCase()) {
        return { status: 200, headers: {}, body: route.handler({ ...req, params }) };
      }
      if (!allowed.includes(route.method)) allowed.push(route.method);
    }
    if (allowed.length) {
      return { status: 405, headers: { Allow: allowed.join(", ") }, body: "Method Not Allowed" };
    }
    return { status: 404, headers: {}, body: "Not Found" };
  }
}

function match(pattern, parts) {
  if (pattern.length !== parts.length) return null;
  const params = {};
  for (let i = 0; i < pattern.length; i++) {
    if (pattern[i].startsWith(":")) {
      if (!parts[i]) return null;
      params[pattern[i].slice(1)] = parts[i];
    } else if (pattern[i] !== parts[i]) return null;
  }
  return params;
}

export function normalize(path) {
  const clean = path.split("?")[0].replace(/\/+$/, "");
  return clean === "" ? "/" : clean;
}
