/**
 * Emit the Signals Python script for a JSON SignalsScriptConfig (argv[2]).
 * Used by tests/dashboard_review_regression/test_codegen_signals_round_trip.py.
 */
import { readFileSync } from 'node:fs';
import { generateSignalsScript } from '../src/utils/codeGenerator';

const configPath = process.argv[2];
if (!configPath) {
  console.error('Usage: tsx codegen_signals_cli.ts <config.json>');
  process.exit(2);
}
process.stdout.write(generateSignalsScript(JSON.parse(readFileSync(configPath, 'utf-8'))));
