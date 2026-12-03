function json<T>(raw: string | undefined, fallback: T): T {
  if (!raw) return fallback;
  try { return JSON.parse(raw) as T; } catch { return fallback; }
}

const githubRepo = import.meta.env.GITHUB_REPO || 'https://github.com/alibaba/atrex-bench';

export const siteConfig = {
  githubRepo,
  legacyV1TagUrl: import.meta.env.LEGACY_V1_URL || `${githubRepo}/releases/tag/v1.0.0`,
  dockerImage:    import.meta.env.DOCKER_IMAGE  || '<YOUR_REGISTRY>/atrex-bench:rocm7.2',
  dataDir:        import.meta.env.DATA_DIR      || 'data',
  defaultHw:      import.meta.env.DEFAULT_HW    || 'H20',
  prodSku:        import.meta.env.PROD_SKU      || 'H20',
  prodHardware:   json<string[]>(import.meta.env.PROD_HARDWARE, ['H20', 'XPU-A']),
  hwShort:        json<Record<string, string>>(import.meta.env.HW_SHORT, {
    'XPU-A': 'XPU-A',
    'H20':   'H20',
  }),
};
