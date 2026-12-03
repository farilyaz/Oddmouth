export type Checkpoint = { id: string; acousticStep: number; vocoderStep: number };
export type Model<T extends Checkpoint = Checkpoint> = { key: string; name: string; note: string; voice: T };

const MODELS = [
  { key: 'oddcompact', name: 'OddCompact', note: 'new · 5.5M · still training', prefix: 'acoustic-oddcompact' },
  { key: 'odddude', name: 'odddude', note: 'original · 14.6M', prefix: 'acoustic-acoustic-0' },
];

/** The site's models, each with its most-trained checkpoint. Missing models are left out. */
export function siteModels<T extends Checkpoint>(voices: T[]): Model<T>[] {
  const ordered = [...voices].sort((a, b) => b.acousticStep - a.acousticStep || b.vocoderStep - a.vocoderStep);
  return MODELS.flatMap(({ prefix, ...model }) => {
    const voice = ordered.find(candidate => candidate.id.startsWith(prefix));
    return voice ? [{ ...model, voice }] : [];
  });
}
