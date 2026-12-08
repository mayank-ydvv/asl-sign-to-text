// English from recognized ASL words (glosses), on device, with a check for words that do not fit
// their place. The rules know the 100 WLASL100 words; any other word passes through unchanged.
// ASL order and grammar differ from English, so this is a best effort: articles, "my" for family,
// verb endings, past tense from BEFORE / FINISH, "is" for "dog black", "to" after GO, "?" for
// WH words, "not" for NO after the subject, "but" between clauses.

type Pos = 'noun' | 'verb' | 'modal' | 'adj' | 'det' | 'wh' | 'time' | 'yesno' | 'conj';
/** count: a/the; mass: none; proper: capitalized, none; family: my. */
type NounKind = 'count' | 'mass' | 'proper' | 'family';

interface Entry {
  pos: Pos;
  kind?: NounKind;
  plural?: string;
  s?: string; // verb: 3rd person singular
  past?: string;
  ing?: string;
}

const N = (kind: NounKind, plural?: string): Entry => ({ pos: 'noun', kind, plural });
const V = (s: string, past: string, ing: string): Entry => ({ pos: 'verb', s, past, ing });

const LEXICON: Record<string, Entry> = {
  book: N('count'), computer: N('count'), chair: N('count'), table: N('count'), dog: N('count'),
  fish: N('count', 'fish'), hat: N('count'), shirt: N('count'), bird: N('count'), cow: N('count'),
  apple: N('count'), jacket: N('count'), letter: N('count'), accident: N('count'),
  color: N('count'), doctor: N('count'), man: N('count', 'men'), woman: N('count', 'women'),
  secretary: N('count', 'secretaries'), year: N('count'), birthday: N('count'),
  city: N('count', 'cities'),
  clothes: N('mass'), candy: N('mass'), corn: N('mass'), medicine: N('mass'), paper: N('mass'),
  pizza: N('mass'), language: N('mass'), basketball: N('mass'), bowling: N('mass'),
  time: N('mass'),
  thanksgiving: N('proper'), africa: N('proper'), thursday: N('proper'),
  mother: N('family'), cousin: N('family'), son: N('family'), family: N('family', 'families'),
  school: N('mass'), bed: N('count'),
  drink: V('drinks', 'drank', 'drinking'), go: V('goes', 'went', 'going'),
  help: V('helps', 'helped', 'helping'), walk: V('walks', 'walked', 'walking'),
  like: V('likes', 'liked', 'liking'), finish: V('finishes', 'finished', 'finishing'),
  graduate: V('graduates', 'graduated', 'graduating'), kiss: V('kisses', 'kissed', 'kissing'),
  study: V('studies', 'studied', 'studying'), change: V('changes', 'changed', 'changing'),
  dance: V('dances', 'danced', 'dancing'), eat: V('eats', 'ate', 'eating'),
  enjoy: V('enjoys', 'enjoyed', 'enjoying'), forget: V('forgets', 'forgot', 'forgetting'),
  give: V('gives', 'gave', 'giving'), meet: V('meets', 'met', 'meeting'),
  play: V('plays', 'played', 'playing'), want: V('wants', 'wanted', 'wanting'),
  work: V('works', 'worked', 'working'), cheat: V('cheats', 'cheated', 'cheating'),
  cook: V('cooks', 'cooked', 'cooking'), decide: V('decides', 'decided', 'deciding'),
  need: V('needs', 'needed', 'needing'), paint: V('paints', 'painted', 'painting'),
  pull: V('pulls', 'pulled', 'pulling'), tell: V('tells', 'told', 'telling'),
  can: { pos: 'modal', s: 'can', past: 'could' },
  many: { pos: 'det' }, all: { pos: 'det' },
  who: { pos: 'wh' }, what: { pos: 'wh' }, how: { pos: 'wh' },
  before: { pos: 'time' }, now: { pos: 'time' }, later: { pos: 'time' }, last: { pos: 'time' },
  yes: { pos: 'yesno' }, no: { pos: 'yesno' },
  but: { pos: 'conj' },
};
for (const a of ['deaf', 'fine', 'thin', 'cool', 'hot', 'black', 'orange', 'blue', 'hearing', 'tall',
  'white', 'wrong', 'pink', 'short', 'dark', 'brown', 'full', 'purple', 'right', 'same']) {
  LEXICON[a] = { pos: 'adj' };
}

/** Verbs followed by "to" + another verb ("want to eat"); "enjoy" takes -ing, "can" the base. */
const TO_VERBS = new Set(['want', 'need', 'like', 'decide', 'forget']);
const MOTION = new Set(['go', 'walk']);
/** Places that take no article after "go to": school, bed, work. */
const BARE_PLACES = new Set(['school', 'bed', 'work']);

const pos = (w: string): Pos | undefined => LEXICON[w]?.pos;
const isVerb = (w: string): boolean => pos(w) === 'verb' || pos(w) === 'modal';

function article(next: string): string {
  return /^[aeiou]/i.test(next) ? 'an' : 'a';
}

function cap(w: string): string {
  return w.charAt(0).toUpperCase() + w.slice(1);
}

interface Phrase {
  words: string[];
  plural: boolean;
}

/** Noun phrase: [many|all] [adj...] noun, as found in gloss[i..]. Returns null if none starts at i. */
function nounPhrase(g: readonly string[], i: number, subject: boolean, verbInClause: boolean,
  after: string | undefined, bare = false): { phrase: Phrase; next: number } | null {
  let j = i;
  const det = pos(g[j]) === 'det' ? g[j++] : null;
  const pre: string[] = [];
  while (pos(g[j]) === 'adj') pre.push(g[j++]);
  const noun = g[j];
  if (pos(noun) !== 'noun' && !(noun === 'work' && after !== undefined && MOTION.has(after))) {
    return null;
  }
  j++;
  // ASL often puts the adjective after the noun ("shirt blue"): attributive when a verb follows
  const post: string[] = [];
  if (verbInClause) while (pos(g[j]) === 'adj') post.push(g[j++]);
  const e: Entry = noun === 'work' ? { pos: 'noun', kind: 'mass' } : LEXICON[noun];
  const motion = after !== undefined && MOTION.has(after);
  const plural = det !== null && e.kind !== 'mass' && e.kind !== 'proper';
  const head = plural ? (e.plural ?? `${noun}s`) : e.kind === 'proper' ? cap(noun) : noun;
  const words: string[] = [];
  if (det) words.push(det);
  const adjs = [...pre, ...post];
  if (!det && after === 'last') {
    // "last year", "last Thursday": no article
  } else if (!det && e.kind === 'family') {
    words.push('my');
  } else if (!det && !bare && e.kind === 'count' && !(motion && BARE_PLACES.has(noun))) {
    words.push(subject || motion ? 'the' : article(adjs[0] ?? noun));
  }
  words.push(...adjs, head);
  if (motion) words.unshift('to');
  else if (noun === 'thursday' && !subject && after !== 'last') words.unshift('on');
  return { phrase: { words, plural }, next: j };
}

/** One clause (no "but") -> English words. */
function clause(g: readonly string[]): { words: string[]; question: boolean } {
  const out: string[] = [];
  let k = 0;
  let lead = '';
  if (pos(g[0]) === 'yesno') {
    lead = g[0];
    k = 1;
  }
  const rest = g.slice(k);
  const verbs = rest.filter(isVerb);
  const finishMarker = rest.includes('finish') && verbs.length > 1;
  const body = rest.filter((w, i) => !(w === 'finish' && finishMarker) && !(w === 'no' && i > 0 && verbs.length > 0));
  const negative = rest.some((w, i) => w === 'no' && i > 0) && verbs.length > 0;
  const past = finishMarker || body.includes('before') ||
    body.some((w, i) => w === 'last' && ['year', 'thursday'].includes(body[i + 1]));
  const hasVerb = body.some(isVerb);
  const question = body.some((w) => pos(w) === 'wh');
  // a lone noun phrase ("apple", "black dog") is a label: no article
  const bare = !hasVerb && body.every((w) => pos(w) === 'noun' || pos(w) === 'adj') &&
    pos(body.at(-1)!) === 'noun';

  let subjectPlural = false;
  let subjectSeen = false;
  let mainDone = false;
  let prevVerb: string | undefined;
  let after: string | undefined;
  for (let i = 0; i < body.length;) {
    const w = body[i];
    const p = pos(w);
    const canBeSubject = !mainDone && !subjectSeen && w !== 'thursday';
    const np = nounPhrase(body, i, canBeSubject, hasVerb, after, bare);
    if (np) {
      if (canBeSubject) {
        subjectSeen = true;
        subjectPlural = np.phrase.plural;
      }
      // "dog black" without a verb: "the dog is black"
      if (!hasVerb && pos(body[np.next]) === 'adj') {
        out.push(...np.phrase.words, past ? (np.phrase.plural ? 'were' : 'was') : np.phrase.plural ? 'are' : 'is');
        after = undefined;
        i = np.next;
        continue;
      }
      out.push(...np.phrase.words);
      after = np.phrase.words.at(-1);
      i = np.next;
      continue;
    }
    if (isVerb(w)) {
      const e = LEXICON[w];
      if (!mainDone) {
        mainDone = true;
        const third = subjectSeen && !subjectPlural;
        if (p === 'modal') {
          out.push(negative ? (past ? 'could not' : 'cannot') : past ? 'could' : 'can');
        } else if (negative) {
          out.push(past ? 'did not' : third ? 'does not' : 'do not', w);
        } else {
          out.push(past ? e.past! : third ? e.s! : w);
        }
      } else if (prevVerb === 'enjoy') {
        out.push(e.ing ?? w);
      } else if (prevVerb !== undefined && TO_VERBS.has(prevVerb) && p === 'verb') {
        out.push('to', w);
      } else {
        out.push(w);
      }
      prevVerb = w;
      after = w;
      i++;
      continue;
    }
    if (w === 'who' && !mainDone && !subjectSeen) subjectSeen = true; // "who eats ...?"
    out.push(w);
    after = w;
    prevVerb = undefined;
    i++;
  }
  if (lead) out.unshift(out.length ? `${lead},` : lead);
  return { words: out, question };
}

/** English sentence for the glosses, e.g. ["mother", "eat", "apple", "before"] ->
 *  "My mother ate an apple before." Empty input -> "". */
export function toEnglish(gloss: readonly string[]): string {
  const g = gloss.map((w) => w.toLowerCase());
  if (!g.length) return '';
  const parts: string[][] = [[]];
  for (const w of g) {
    if (w === 'but') parts.push([]);
    else parts[parts.length - 1].push(w);
  }
  const clauses = parts.filter((p) => p.length).map(clause);
  if (!clauses.length) return 'But.';
  const text = clauses.map((c) => c.words.join(' ')).join(', but ');
  const question = clauses.some((c) => c.question);
  const s = text.replace(/\b(a) (?=[aeiou])/gi, 'an ');
  return cap(s) + (question ? '?' : '.');
}

/** For each gloss, true if it does not fit its place (a likely misreading). Conservative: only
 *  patterns English and ASL both rule out. */
export function misfits(gloss: readonly string[]): boolean[] {
  const g = gloss.map((w) => w.toLowerCase());
  return g.map((w, i) => {
    const prev = g[i - 1];
    const next = g[i + 1];
    if (w === 'but') return i === 0 || i === g.length - 1 || next === 'but';
    if (w === 'can') return next === undefined || !isVerb(next) || next === 'can';
    if (pos(w) === 'det') {
      const j = g.slice(i + 1).findIndex((x) => pos(x) !== 'adj');
      return j < 0 || pos(g[i + 1 + j]) !== 'noun';
    }
    if (w === 'yes') return i > 0 && prev !== 'but';
    if (prev !== undefined && w === prev) return true; // the same sign twice in a row
    const p = pos(w);
    return p !== undefined && (p === 'wh' || p === 'yesno') && pos(prev) === p;
  });
}
