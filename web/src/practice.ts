// Practice mode (spec phase 9): show a random word, grade the next accepted sign, keep a streak.

export interface Attempt {
  pass: boolean;
  /** Highest probability the model gave the target word during this attempt. */
  targetP: number;
}

export class Practice {
  target = -1;
  streak = 0;
  bestStreak = 0;
  private targetP = 0;

  constructor(private readonly nClasses: number, private readonly rand: () => number = Math.random) {}

  /** Pick a new target word, different from the current one. */
  next(): number {
    let t = Math.floor(this.rand() * this.nClasses);
    if (t === this.target) t = (t + 1) % this.nClasses;
    this.target = t;
    this.targetP = 0;
    return t;
  }

  /** Track the model's confidence in the target word (call after every prediction). */
  observe(probs: ArrayLike<number>): void {
    if (this.target >= 0 && probs[this.target] > this.targetP) this.targetP = probs[this.target];
  }

  /** Grade an accepted word against the target. */
  grade(accepted: number): Attempt {
    const pass = accepted === this.target;
    this.streak = pass ? this.streak + 1 : 0;
    this.bestStreak = Math.max(this.bestStreak, this.streak);
    return { pass, targetP: this.targetP };
  }

  skip(): number {
    this.streak = 0;
    return this.next();
  }
}
