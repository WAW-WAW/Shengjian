"""Assemble native 24 kHz PCM without trimming speech or doubling existing pauses."""
from array import array
from functools import lru_cache
from math import log10, tanh
from statistics import median


def quiet_edge(pcm, rate, *, tail=False):
    samples = memoryview(pcm).cast("h")
    window = rate // 100
    count = 0
    for start in range(0, min(len(samples), rate // 2) - window + 1, window):
        offset = len(samples) - start - window if tail else start
        section = samples[offset:offset + window]
        if sum(x*x for x in section) > window * (32768**2 * 10**(-4.5)):
            break
        count += window
    return count


def spoken_gain(pcm, rate):
    samples = memoryview(pcm).cast("h")
    window = rate // 100
    energies = []
    for start in range(0,len(samples)-window+1,4*window):
        energy = sum(x*x for x in samples[start:start+window]) / (window*32768**2)
        if energy > .0001:
            energies.append(energy)
    if not energies:
        return 0.
    return round(max(-4., min(4., -20 - 10 * log10(median(energies)))), 1)


@lru_cache(maxsize=8)
def gain_table(decibels):
    gain = 10**(decibels/20)
    knee = 30000
    def scale(sample):
        value = sample * gain
        excess = abs(value) - knee
        if excess > 0:
            value = (1 if value > 0 else -1)*(knee + (32767-knee)*tanh(excess/(32767-knee)))
        return round(value)
    # Signed input is indexed directly, including Python's negative indices.
    return array("h",(scale(n if n<32768 else n-65536) for n in range(65536)))


def target_pause(previous, rate):
    mark = previous.rstrip(' ”’」』）)》〉】]"\'\u3000')[-1:]
    return round(rate*(.14 if mark in ("，",",","、","；",";","：",":") else .26))


def join_segment(raw, rate, gain_db, previous_text=None, previous_tail=0):
    data = array("h")
    data.frombytes(raw)
    if gain_db:
        lookup = gain_table(gain_db)
        data = array("h", map(lookup.__getitem__, data))
    # Only soften an actual discontinuity at a cut. Already quiet edges stay intact.
    fade = min(rate//200,len(data)//2)
    if fade and abs(data[0])>184:
        for i in range(fade):
            data[i] = round(data[i]*i/fade)
    if fade and abs(data[-1])>184:
        for i in range(fade):
            data[-1-i] = round(data[-1-i]*i/fade)
    result = data.tobytes()
    gap = 0 if previous_text is None else max(0,target_pause(previous_text,rate)-previous_tail-quiet_edge(result,rate))
    return bytes(2*gap)+result
