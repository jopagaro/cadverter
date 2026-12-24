// The engine's HTTP API (src/cadvert/server.py), as this page uses it.

export class EngineError extends Error {
  constructor(message, code) {
    super(message);
    this.code = code;
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, { cache: 'no-store', ...options });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new EngineError('The engine isn’t answering. Restart CADVERT and try again.', 'unreachable');
  }
  if (response.ok) return response;
  const { detail } = await response.json().catch(() => ({}));
  if (typeof detail === 'string') throw new EngineError(detail, response.status);
  throw new EngineError(detail?.message || `The engine answered with error ${response.status}.`, detail?.error);
}

const json = async (path, options) => (await request(path, options)).json();
const post = (body, headers) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json', ...headers },
  body: JSON.stringify(body),
});
const keyHeader = (provider) => (provider === 'anthropic' ? 'X-Anthropic-Key' : 'X-OpenAI-Key');

export const config = () => json('/config');
export const design = (kind) => json('/design', post({ kind }));
/** A drawing, or one sheet of a set of them, counted from 0. */
export const drawing = (session, sheet = 0) => json(`/drawing/${session}${sheet ? `?sheet=${sheet}` : ''}`);
export const face = (session, id) => json(`/face/${session}/${id}`);
export const mesh = async (session) => (await request(`/mesh/${session}`)).arrayBuffer();
export const exportFile = async (session, kind, sheet = 0) =>
  (await request(`/export/${session}/${kind}${sheet ? `?sheet=${sheet}` : ''}`)).blob();
export const tool = (session, name, args) => json(`/tool/${session}`, post({ name, arguments: args }));
export const forget = (session) => fetch(`/session/${session}`, { method: 'DELETE' }).catch(() => {});

export function convert(file) {
  const body = new FormData();
  body.append('file', file);
  return json('/convert', { method: 'POST', body });
}

/** The models this key can use, or the engine's suggestions without one. */
export const models = (provider, key) =>
  json(`/models?provider=${provider}`, { headers: key ? { [keyHeader(provider)]: key } : {} });

/**
 * Send the conversation and yield what comes back: {content}, {tool_call}, {highlight} and
 * {part} objects, in order. Throws if the model or the engine reports an error. *sheet* is the
 * one on screen, for a set of drawings.
 */
export async function* chat(session, messages, { provider, model, key, ui, signal, sheet }) {
  const response = await request(`/chat/${session}`, {
    ...post({ messages, rich: true, viewer: true, sheet, ...(ui && { ui }) },
      { 'X-Provider': provider, 'X-Model': model, [keyHeader(provider)]: key }),
    signal,
  });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const lines = buffer.split('\n');
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      if (line === 'data: [DONE]') return;
      const event = JSON.parse(line.slice(6));
      if (event.error) throw new EngineError(event.error);
      yield event;
    }
  }
}
