import assert from 'node:assert/strict';
import test from 'node:test';
import { siteModels } from '../app/lib/models.ts';

const voice = (id, acousticStep, vocoderStep) => ({ id, acousticStep, vocoderStep });

test('offers the most-trained checkpoint of each model', () => {
  const models = siteModels([
    voice('acoustic-acoustic-0150000-v0013893', 150000, 13893),
    voice('acoustic-oddcompact-36k-0036000-v0150000', 36000, 150000),
    voice('acoustic-acoustic-local-0020592-v0254222', 20592, 254222),
    voice('acoustic-acoustic-0150000-v0254222', 150000, 254222),
    voice('acoustic-oddcompact-200k-0200000-v0150000', 200000, 150000),
  ]);
  assert.deepEqual(models.map(m => [m.key, m.voice.id]), [
    ['oddcompact', 'acoustic-oddcompact-200k-0200000-v0150000'],
    ['odddude', 'acoustic-acoustic-0150000-v0254222'],
  ]);
});

test('leaves out models without a checkpoint', () => {
  assert.deepEqual(siteModels([voice('vocoder-vocoder-0000160', 0, 160)]), []);
});
