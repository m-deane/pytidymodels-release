// Runs the mirror's handler against a local HTTP server standing in for the
// Space: node --test (Node 22+).
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import zlib from 'node:zlib';
import { forward, PATH_PARAM } from './api/proxy.js';

let server;
let space;
const seen = [];

before(async () => {
  server = http.createServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      seen.push({ method: req.method, url: req.url, headers: req.headers, body: Buffer.concat(chunks).toString() });
      if (req.url.startsWith('/redirect')) {
        res.writeHead(307, { location: `${space}/dashboard/details?x=1` });
        return res.end();
      }
      if (req.url.startsWith('/gzip')) {
        res.writeHead(200, { 'content-encoding': 'gzip', 'content-type': 'text/plain' });
        return res.end(zlib.gzipSync('compressed body'));
      }
      res.writeHead(req.url.startsWith('/missing') ? 404 : 200, {
        'content-type': 'application/json',
        'set-cookie': 'spaces-jwt=abc; Path=/',
      });
      res.end(JSON.stringify({ path: req.url }));
    });
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  space = `http://127.0.0.1:${server.address().port}`;
});

after(() => server.close());

const env = () => ({ HF_TOKEN: 'hf_test_token', HF_SPACE_URL: space });
const mirror = (path, query = '') => `https://mirror.example.com/api/proxy?${PATH_PARAM}=${encodeURIComponent(path)}${query}`;

test('forwards the path and query, with the token and without Vercel headers', async () => {
  seen.length = 0;
  const res = await forward(
    new Request(mirror('api/experiments/runs', '&limit=1'), {
      headers: {
        authorization: 'Bearer client-value',
        cookie: '_vercel_jwt=secret',
        'x-vercel-id': 'abc',
        'x-forwarded-for': '1.2.3.4',
        accept: 'application/json',
      },
    }),
    env(),
  );
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), { path: '/api/experiments/runs?limit=1' });
  const h = seen[0].headers;
  assert.equal(h.authorization, 'Bearer hf_test_token');
  assert.equal(h.cookie, undefined);
  assert.equal(h['x-vercel-id'], undefined);
  assert.equal(h['x-forwarded-for'], undefined);
  assert.equal(h.accept, 'application/json');
  assert.equal(h.host, new URL(space).host);
  assert.equal(res.headers.get('set-cookie'), 'spaces-jwt=abc; Path=/');
});

test('the site root maps to the Space root', async () => {
  seen.length = 0;
  const res = await forward(new Request(mirror('')), env());
  assert.equal(res.status, 200);
  assert.equal(seen[0].url, '/');
});

test('streams a POST body through', async () => {
  seen.length = 0;
  const body = JSON.stringify({ config: { models: ['linear_reg'] } });
  const res = await forward(
    new Request(mirror('api/workflow/run'), { method: 'POST', body, headers: { 'content-type': 'application/json' } }),
    env(),
  );
  assert.equal(res.status, 200);
  assert.equal(seen[0].method, 'POST');
  assert.equal(seen[0].body, body);
});

test('keeps upstream status codes', async () => {
  const res = await forward(new Request(mirror('missing')), env());
  assert.equal(res.status, 404);
});

test('a redirect to the Space comes back to the mirror', async () => {
  const res = await forward(new Request(mirror('redirect')), env());
  assert.equal(res.status, 307);
  assert.equal(res.headers.get('location'), 'https://mirror.example.com/dashboard/details?x=1');
});

test('a decoded body is not labelled with the upstream encoding', async () => {
  const res = await forward(new Request(mirror('gzip')), env());
  assert.equal(res.headers.get('content-encoding'), null);
  assert.equal(await res.text(), 'compressed body');
});

test('without HF_TOKEN it says so instead of forwarding', async () => {
  seen.length = 0;
  const res = await forward(new Request(mirror('api/health')), { HF_SPACE_URL: space });
  assert.equal(res.status, 500);
  assert.match(await res.text(), /HF_TOKEN/);
  assert.equal(seen.length, 0);
});

test('an unreachable Space is a 502', async () => {
  const res = await forward(new Request(mirror('x')), { HF_TOKEN: 't', HF_SPACE_URL: 'http://127.0.0.1:1' });
  assert.equal(res.status, 502);
});
