// Forwards every request to the dashboard's Hugging Face Space, so this Vercel
// project serves the same app and API as the Space, always at its current
// deploy. vercel.json rewrites every path here as ?__mirror_path=<path>.
//
// Environment (set in the Vercel project, never committed):
//   HF_TOKEN      Hugging Face token with read access to the private Space.
//   HF_SPACE_URL  Optional; defaults to the dashboard Space's own host.

export const DEFAULT_SPACE_URL = 'https://helwyr55-py-tidymodels-dashboard.hf.space';
export const PATH_PARAM = '__mirror_path';

// Request headers that describe the hop to Vercel, or carry Vercel's own
// session (Deployment Protection's _vercel_jwt cookie), and must not reach the
// Space. The client's Authorization is replaced by the token.
const DROP_REQUEST_HEADERS = new Set([
  'host',
  'connection',
  'keep-alive',
  'transfer-encoding',
  'upgrade',
  'te',
  'trailer',
  'proxy-authorization',
  'authorization',
  'cookie',
  'content-length',
  'forwarded',
]);

// fetch() has already decoded the body, so the upstream encoding and length
// no longer describe what is sent on.
const DROP_RESPONSE_HEADERS = new Set([
  'connection',
  'keep-alive',
  'transfer-encoding',
  'content-encoding',
  'content-length',
]);

function upstreamUrl(requestUrl, spaceUrl) {
  const incoming = new URL(requestUrl);
  const path = incoming.searchParams.get(PATH_PARAM) ?? incoming.pathname.replace(/^\/+/, '');
  incoming.searchParams.delete(PATH_PARAM);
  const target = new URL(spaceUrl);
  target.pathname = '/' + path.replace(/^\/+/, '');
  target.search = incoming.searchParams.toString();
  return target;
}

function forwardHeaders(headers, token) {
  const out = new Headers();
  for (const [name, value] of headers) {
    const key = name.toLowerCase();
    if (DROP_REQUEST_HEADERS.has(key) || key.startsWith('x-vercel-') || key.startsWith('x-forwarded-')) {
      continue;
    }
    out.append(name, value);
  }
  out.set('authorization', `Bearer ${token}`);
  return out;
}

function responseHeaders(headers, space, requestUrl) {
  const out = new Headers();
  for (const [name, value] of headers) {
    if (DROP_RESPONSE_HEADERS.has(name.toLowerCase())) continue;
    out.append(name, value);
  }
  // A redirect to the Space's own host is sent back to this mirror instead.
  const location = out.get('location');
  if (location) {
    const target = new URL(location, space);
    if (target.origin === space.origin) {
      const mirror = new URL(requestUrl);
      out.set('location', mirror.origin + target.pathname + target.search + target.hash);
    }
  }
  return out;
}

export async function forward(request, env = process.env, fetchImpl = fetch) {
  const token = env.HF_TOKEN;
  if (!token) {
    return new Response(
      'This mirror has no HF_TOKEN set. Add a Hugging Face read token as the HF_TOKEN environment variable of the Vercel project and redeploy.',
      { status: 500, headers: { 'content-type': 'text/plain; charset=utf-8' } },
    );
  }
  const space = new URL(env.HF_SPACE_URL || DEFAULT_SPACE_URL);
  const target = upstreamUrl(request.url, space);
  const hasBody = !['GET', 'HEAD'].includes(request.method);

  let upstream;
  try {
    upstream = await fetchImpl(target, {
      method: request.method,
      headers: forwardHeaders(request.headers, token),
      body: hasBody ? request.body : undefined,
      duplex: hasBody ? 'half' : undefined,
      redirect: 'manual',
      signal: request.signal,
    });
  } catch (error) {
    return new Response(`The Hugging Face Space did not answer: ${error.message}`, {
      status: 502,
      headers: { 'content-type': 'text/plain; charset=utf-8' },
    });
  }

  return new Response(request.method === 'HEAD' ? null : upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: responseHeaders(upstream.headers, space, request.url),
  });
}

export const GET = (request) => forward(request);
export const HEAD = (request) => forward(request);
export const POST = (request) => forward(request);
export const PUT = (request) => forward(request);
export const PATCH = (request) => forward(request);
export const DELETE = (request) => forward(request);
export const OPTIONS = (request) => forward(request);
