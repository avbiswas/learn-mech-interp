// Worker in front of the book's static assets (book/).
// Only /relay/* reaches this code (see run_worker_first in wrangler.jsonc);
// every other path is served straight from the assets, as before.
//
// /relay/* is a reverse proxy to PostHog, so analytics requests go to our
// own domain and ad blockers don't drop them.
const REGION = "us"; // "us" or "eu": must match the PostHog project
const API_HOST = `${REGION}.i.posthog.com`;
const ASSET_HOST = `${REGION}-assets.i.posthog.com`;
const PREFIX = "/relay";

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith(PREFIX + "/")) return env.ASSETS.fetch(request);

    const path = url.pathname.slice(PREFIX.length) + url.search;
    const isStatic = path.startsWith("/static/");
    const upstream = `https://${isStatic ? ASSET_HOST : API_HOST}${path}`;

    if (isStatic) {
      const cache = caches.default;
      let res = await cache.match(request);
      if (!res) {
        res = await fetch(upstream);
        ctx.waitUntil(cache.put(request, res.clone()));
      }
      return res;
    }

    const headers = new Headers(request.headers);
    headers.delete("cookie");
    const ip = request.headers.get("cf-connecting-ip");
    if (ip) headers.set("X-Forwarded-For", ip); // keeps GeoIP (country/city) correct
    return fetch(upstream, {
      method: request.method,
      headers,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      redirect: "follow",
    });
  },
};
