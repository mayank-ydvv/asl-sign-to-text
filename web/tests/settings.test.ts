import { afterEach, describe, expect, it } from 'vitest';
import { loadSettings, type Settings } from '../src/ui';

const DEFAULTS: Settings = { threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6, skeleton: true, deviceId: '' };

function withStorage(value: string | null): void {
  Object.defineProperty(globalThis, 'localStorage', {
    value: { getItem: () => value, setItem: () => undefined },
    configurable: true,
  });
}

afterEach(() => {
  Reflect.deleteProperty(globalThis, 'localStorage');
});

describe('loadSettings', () => {
  it('uses valid saved values', () => {
    withStorage(JSON.stringify({ threshold: 0.75, votes: 4, skeleton: false, deviceId: 'cam2' }));
    expect(loadSettings(DEFAULTS)).toEqual({ ...DEFAULTS, threshold: 0.75, votes: 4, skeleton: false, deviceId: 'cam2' });
  });

  it('keeps defaults for wrong types, out-of-range values and unknown keys', () => {
    withStorage(JSON.stringify({ threshold: 'high', votes: 50, predictEvery: -1, windowS: null, skeleton: 'no', extra: 1 }));
    expect(loadSettings(DEFAULTS)).toEqual(DEFAULTS);
  });

  it('survives corrupt JSON, non-objects and blocked storage', () => {
    withStorage('{not json');
    expect(loadSettings(DEFAULTS)).toEqual(DEFAULTS);
    withStorage('42');
    expect(loadSettings(DEFAULTS)).toEqual(DEFAULTS);
    Object.defineProperty(globalThis, 'localStorage', {
      get() { throw new Error('blocked'); },
      configurable: true,
    });
    expect(loadSettings(DEFAULTS)).toEqual(DEFAULTS);
  });
});
