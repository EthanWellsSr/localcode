// A minimal request router: register handlers by method and path, then dispatch requests.

export class Router {
  constructor() {
    this.routes = [];
  }

  add(method, path, handler) {
    this.routes.push({ method: method.toUpperCase(), path, handler });
    return this;
  }

  get(path, handler) {
    return this.add("GET", path, handler);
  }

  post(path, handler) {
    return this.add("POST", path, handler);
  }

  // Returns { status, headers, body }. Handlers receive req and return the body.
  dispatch(req) {
    const path = normalize(req.path);
    for (const route of this.routes) {
      if (route.method === req.method.toUpperCase() && route.path === path) {
        return { status: 200, headers: {}, body: route.handler(req) };
      }
    }
    return { status: 404, headers: {}, body: "Not Found" };
  }
}

export function normalize(path) {
  const clean = path.split("?")[0].replace(/\/+$/, "");
  return clean === "" ? "/" : clean;
}
