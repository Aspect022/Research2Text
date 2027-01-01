const LOCAL = ['localhost', '127.0.0.1'].includes(location.hostname);

/** The answer from the local server, or an error with a message people can act on. */
export async function call<T = unknown>(path: string, options?: RequestInit): Promise<T> {
  let reply: Response;
  try {
    reply = await fetch(path, options);
  } catch {
    throw new Error('The local server stopped answering. Start it again, then retry.');
  }
  if (reply.status === 204) return undefined as T;
  const body = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'The server did not accept this. Try something shorter.');
  return body;
}

/** The server runs generated code, so it only ever exists on your own computer. */
export const serverIsThere = async () => LOCAL && !!(await call<{ ok: boolean }>('/api/health').catch(() => null))?.ok;
