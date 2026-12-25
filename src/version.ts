import { createRequire } from 'node:module';

/** The one version this package reports on every wire it speaks (ACP clientInfo, MCP serverInfo). */
export const VERSION: string = createRequire(import.meta.url)('../package.json').version;
