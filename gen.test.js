import test from 'node:test';
import assert from 'node:assert/strict';
import { CharLM } from './generator.js';
test('generator analytic gradient matches numeric gradient', () => {
  const lm = new CharLM({ chars: [...'abcdef\n'] }), S = lm.samples('abcabcfedabc\n'), { g } = lm.lossGrad(S), eps = 1e-2;
  for (const i of [3, lm.oW1 + 17, lm.ob1 + 5, lm.oW2 + 9, lm.ob2 + 2]) {
    const p0 = lm.P[i]; lm.P[i] = p0 + eps; const a = lm.lossGrad(S).loss; lm.P[i] = p0 - eps; const b = lm.lossGrad(S).loss; lm.P[i] = p0;
    assert.ok(Math.abs((a - b) / (2 * eps) - g[i]) < 5e-3, `param ${i}`);
  }
});
test('generator learns a tiny corpus and reproduces it', async () => {
  const lm = await CharLM.train('س: الف\nج: ب\n'.repeat(60), { epochs: 8, maxSteps: 30, batchSize: 16 });
  assert.ok(lm.report.trainPpl < 2); assert.equal(lm.gen('س: الف\nج:', { temp: .1, topK: 2, seed: 1 }).trim(), 'ب');
  assert.equal(new CharLM(JSON.parse(JSON.stringify(lm.toJSON()))).gen('س: الف\nج:', { temp: .1, topK: 2, seed: 1 }).trim(), 'ب');
});
