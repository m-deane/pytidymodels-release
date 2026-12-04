import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import FeatureSelectionPage from '../FeatureSelectionPage';

describe('FeatureSelectionPage header structure', () => {
  it('renders an h2 title, no h1 and no nested <main>', () => {
    const { container } = render(<FeatureSelectionPage />);
    expect(screen.getByRole('heading', { name: 'Feature selection', level: 2 })).toBeTruthy();
    expect(container.querySelector('h1')).toBeNull();
    expect(container.querySelector('main')).toBeNull();
    const split = container.querySelector('.ipad-portrait-stack');
    expect(split).toBeTruthy();
    expect(split?.className).toContain('landscape:min-[1024px]:grid-cols-[320px_minmax(0,1fr)]');
  });
});
