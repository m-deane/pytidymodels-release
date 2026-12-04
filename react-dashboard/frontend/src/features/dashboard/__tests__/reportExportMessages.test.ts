import { describe, expect, it } from 'vitest';
import { htmlExportFailureNotice } from '../reportExportMessages';

describe('htmlExportFailureNotice', () => {
  it('says what happened and what to do next in plain sentences', () => {
    const notice = htmlExportFailureNotice();
    expect(notice.title).toBe('The HTML report could not be built for this run.');
    expect(notice.detail).toContain('PDF (Print)');
  });

  it('carries no exception text or endpoint name', () => {
    const { title, detail } = htmlExportFailureNotice();
    const text = `${title} ${detail}`;
    expect(text).not.toMatch(/NoneType|not supported|snapshot|\/api\//i);
  });
});
