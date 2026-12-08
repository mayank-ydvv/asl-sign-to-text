import { describe, expect, it } from 'vitest';
import { misfits, toEnglish } from '../src/grammar';
import labels from '../public/models/labels.json';

const en = (s: string) => toEnglish(s.split(' '));

describe('toEnglish', () => {
  it.each([
    ['mother eat apple', 'My mother eats an apple.'],
    ['mother eat apple before', 'My mother ate an apple before.'],
    ['man eat finish', 'The man ate.'],
    ['man eat pizza finish', 'The man ate pizza.'],
    ['dog black', 'The dog is black.'],
    ['many dog black', 'Many dogs are black.'],
    ['want blue shirt', 'Want a blue shirt.'],
    ['woman want eat', 'The woman wants to eat.'],
    ['son enjoy dance', 'My son enjoys dancing.'],
    ['cousin can cook', 'My cousin can cook.'],
    ['cousin no can cook', 'My cousin cannot cook.'],
    ['mother no like candy', 'My mother does not like candy.'],
    ['go school', 'Go to school.'],
    ['doctor go city', 'The doctor goes to the city.'],
    ['man go work now', 'The man goes to work now.'],
    ['family go africa last year', 'My family went to Africa last year.'],
    ['mother cook thursday', 'My mother cooks on Thursday.'],
    ['who eat apple', 'Who eats an apple?'],
    ['what', 'What?'],
    ['yes', 'Yes.'],
    ['yes fine', 'Yes, fine.'],
    ['no', 'No.'],
    ['mother tall but son short', 'My mother is tall, but my son is short.'],
    ['eat orange', 'Eat orange.'],
    ['give man book', 'Give a man a book.'],
    ['hello world', 'Hello world.'],
    ['birthday', 'Birthday.'],
    ['black dog', 'Black dog.'],
    ['mother', 'My mother.'],
  ])('%s -> %s', (gloss, english) => {
    expect(en(gloss)).toBe(english);
  });

  it('is empty for no words and handles every label', () => {
    expect(toEnglish([])).toBe('');
    for (const w of labels as string[]) expect(toEnglish([w])).toMatch(/^[A-Z].*[.?]$/);
  });
});

describe('misfits', () => {
  it.each([
    ['mother eat apple', [false, false, false]],
    ['but mother eat', [true, false, false]],
    ['mother eat but', [false, false, true]],
    ['mother can apple', [false, true, false]],
    ['many eat', [true, false]],
    ['many blue shirt', [false, false, false]],
    ['mother yes eat', [false, true, false]],
    ['yes mother eat', [false, false, false]],
    ['eat eat', [false, true]],
    ['who what', [false, true]],
  ])('%s', (gloss, flags) => {
    expect(misfits(gloss.split(' '))).toEqual(flags);
  });
});
