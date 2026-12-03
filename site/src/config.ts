function parseStringArray(raw: string | undefined, fallback: string[]): string[] {
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed) && parsed.every((item) => typeof item === 'string')) {
      return parsed;
    }
  } catch {
    // ignore malformed env JSON
  }
  return fallback;
}

function parseStringRecord(
  raw: string | undefined,
  fallback: Record<string, string>,
): Record<string, string> {
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw);
    if (
      parsed &&
      typeof parsed === 'object' &&
      !Array.isArray(parsed) &&
      Object.values(parsed).every((v) => typeof v === 'string')
    ) {
      return parsed as Record<string, string>;
    }
  } catch {
    // ignore malformed env JSON
  }
  return fallback;
}

const githubRepo = import.meta.env.GITHUB_REPO || 'https://github.com/alibaba/atrex-bench';

export const siteConfig = {
  githubRepo,
  legacyV1TagUrl: import.meta.env.LEGACY_V1_URL || `${githubRepo}/releases/tag/v0.1.0`,
  dataDir:        import.meta.env.DATA_DIR      || 'data',
  defaultHw:      import.meta.env.DEFAULT_HW    || 'H20',
  prodHardware:   parseStringArray(import.meta.env.PROD_HARDWARE, ['H20', 'XPU-A']),
  hwShort:        parseStringRecord(import.meta.env.HW_SHORT, {
    'XPU-A': 'XPU-A',
    'H20':   'H20',
  }),
};
