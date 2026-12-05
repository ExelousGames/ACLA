import { decodeTimerOcr } from './recorded-timer-ocr';

const alphabet = '_0123456789';
const steps = 16;

function logitsFor(sequence: string, uncertainStep = -1) {
    const logits = new Float32Array(alphabet.length * steps).fill(-6);
    Array.from(sequence.padEnd(steps, '_')).forEach((token, step) => {
        const index = alphabet.indexOf(token);
        logits[index * steps + step] = step === uncertainStep ? -5 : 6;
    });
    return logits;
}

it('decodes repeated digits only when separated by a CTC blank', () => {
    expect(decodeTimerOcr(logitsFor('__22_2__222'))).toBe('222');
    expect(decodeTimerOcr(logitsFor('222'))).toBe('2');
});

it('preserves leading zeros and accepts a single field of up to three digits', () => {
    expect(decodeTimerOcr(logitsFor('__00_3_1__'))).toBe('031');
    expect(decodeTimerOcr(logitsFor('__00_2__'))).toBe('02');
    expect(decodeTimerOcr(logitsFor('__7__'))).toBe('7');
    expect(decodeTimerOcr(logitsFor('__1_2_3_4__'))).toBeNull();
});

it('suppresses uncertain fields and blank predictions', () => {
    expect(decodeTimerOcr(logitsFor('123', 2))).toBeNull();
    expect(decodeTimerOcr(logitsFor(''))).toBeNull();
    expect(decodeTimerOcr(new Float32Array(1))).toBeNull();
});
