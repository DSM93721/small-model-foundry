export class FoundryError extends Error {
  constructor(code, message, details = undefined, exitCode = 2) {
    super(message);
    this.name = 'FoundryError';
    this.code = code;
    this.details = details;
    this.exitCode = exitCode;
  }
}

export function fail(code, message, details = undefined, exitCode = 2) {
  throw new FoundryError(code, message, details, exitCode);
}
