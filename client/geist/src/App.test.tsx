import React from 'react';
import { render, screen, within } from '@testing-library/react';
import App from './App';

test('renders the requested sidebar navigation in order', () => {
  render(<App />);

  const sidebar = screen.getByRole('complementary', { name: /primary/i });
  const navigation = within(sidebar).getByRole('navigation');
  const navigationLinks = within(navigation).getAllByRole('link');

  expect(within(sidebar).getByText(/Geist/i)).toBeInTheDocument();
  expect(navigationLinks).toHaveLength(8);
  expect(navigationLinks[0]).toHaveAccessibleName(/Chat/);
  expect(navigationLinks[1]).toHaveAccessibleName(/Media/);
  expect(navigationLinks[2]).toHaveAccessibleName(/Models/);
  expect(navigationLinks[3]).toHaveAccessibleName(/Activity/);
  expect(navigationLinks[4]).toHaveAccessibleName(/Agents/);
  expect(navigationLinks[5]).toHaveAccessibleName(/Settings/);
  expect(navigationLinks[6]).toHaveAccessibleName('Tools Tools and MCPs');
  expect(navigationLinks[7]).toHaveAccessibleName(/Files/);
  expect(within(navigation).queryByText(/Workflows/i)).not.toBeInTheDocument();
});
