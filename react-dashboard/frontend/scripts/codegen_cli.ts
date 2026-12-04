/**
 * Code-gen CLI harness.
 *
 * Reads a JSON workflow config from argv[2], invokes generateFullScript,
 * and writes the resulting Python to stdout. Used by the
 * tests/dashboard_review_regression/test_codegen_round_trip.py CI test
 * so we can execute the emitted snippet against real fixtures.
 *
 * Usage:  npx tsx scripts/codegen_cli.ts <path-to-config.json>
 */
import { readFileSync } from 'node:fs';
import { generateFullScript } from '../src/utils/codeGenerator';

function main(): void {
  const configPath = process.argv[2];
  if (!configPath) {
    console.error('Usage: tsx codegen_cli.ts <path-to-config.json>');
    process.exit(2);
  }

  const raw = readFileSync(configPath, 'utf-8');
  const config = JSON.parse(raw);

  const script = generateFullScript(config);
  process.stdout.write(script.fullCode);
}

main();
