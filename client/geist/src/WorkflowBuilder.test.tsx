import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import WorkflowBuilder from './WorkflowBuilder';
import { installResizeObserverMock } from './testUtils/mockResizeObserver';

jest.mock('reactflow', () => {
  const React = require('react');

  return {
    __esModule: true,
    default: ({ children, nodes, onNodeClick }: any) => React.createElement('div', { 'data-testid': 'workflow-canvas' },
      children, nodes.map((node: any) => React.createElement('button', { key: node.id, onClick: () => onNodeClick({}, node) }, node.data.label))),
    Background: () => null,
    Controls: () => null,
    MiniMap: () => null,
    Handle: () => null,
    Position: { Top: 'top', Bottom: 'bottom' },
    MarkerType: { ArrowClosed: 'arrowclosed' },
    addEdge: (connection: unknown, edges: unknown[]) => [...edges, connection],
    useNodesState: (initial: unknown[]) => {
      const [nodes, setNodes] = React.useState(initial);
      return [nodes, setNodes, jest.fn()];
    },
    useEdgesState: (initial: unknown[]) => {
      const [edges, setEdges] = React.useState(initial);
      return [edges, setEdges, jest.fn()];
    },
  };
});

const mockGetWorkflow = jest.fn();
const mockRunWorkflow = jest.fn();
let mockError: string | null = null;
const mockUpdateWorkflow = jest.fn();

jest.mock('./Hooks/useWorkflows', () => ({
  __esModule: true,
  default: () => ({
    workflows: [
      {
        workflow_id: 7,
        user_id: 1,
        name: 'Morning prep',
        steps: [],
      },
    ],
    createWorkflow: jest.fn(),
    updateWorkflow: mockUpdateWorkflow,
    getWorkflow: mockGetWorkflow,
    runWorkflow: mockRunWorkflow,
    error: mockError,
    runLoading: false,
    runResult: null,
    setRunResult: jest.fn(),
  }),
}));

describe('Workflow library panel', () => {
  beforeEach(() => {
    window.localStorage.clear();
    mockUpdateWorkflow.mockReset();
    mockUpdateWorkflow.mockResolvedValue({
      workflow_id: 7,
      user_id: 1,
      name: 'Morning routine',
      steps: [],
    });
  });

  it('only adds an external scrollbar gap while the workflow drawer overflows', () => {
    const resizeObserver = installResizeObserverMock();
    const renderResult = render(
      <MemoryRouter initialEntries={['/workflows']}>
        <WorkflowBuilder />
      </MemoryRouter>
    );

    try {
      const library = screen.getByRole('complementary', { name: 'Workflow library' });
      const libraryScroll = library.querySelector<HTMLDivElement>('.stage-panel-surface');
      expect(libraryScroll).not.toBeNull();
      expect(library).not.toHaveClass('stage-panel-scrollbar-visible');

      fireEvent.click(within(library).getByRole('button', { name: 'Expand workflow library' }));

      let scrollHeight = 700;
      Object.defineProperty(libraryScroll, 'clientHeight', {
        configurable: true,
        get: () => 500,
      });
      Object.defineProperty(libraryScroll, 'scrollHeight', {
        configurable: true,
        get: () => scrollHeight,
      });

      act(() => resizeObserver.trigger(libraryScroll as HTMLDivElement));
      expect(library).toHaveClass('stage-panel-scrollbar-visible');

      scrollHeight = 500;
      act(() => resizeObserver.trigger(libraryScroll as HTMLDivElement));
      expect(library).not.toHaveClass('stage-panel-scrollbar-visible');
    } finally {
      renderResult.unmount();
      resizeObserver.restore();
    }
  });

  it('uses the same compact-to-stage panel interaction and inline renaming as Chat', async () => {
    render(
      <MemoryRouter initialEntries={['/workflows']}>
        <WorkflowBuilder />
      </MemoryRouter>
    );

    const library = screen.getByRole('complementary', { name: 'Workflow library' });
    expect(library).toHaveAttribute('data-state', 'minimized');
    expect(library).toHaveClass('stage-panel-minimized');
    const workflowStage = library.closest('.workflow-stage');
    expect(workflowStage).not.toBeNull();
    expect(within(library).getByRole('button', { name: 'New workflow' })).toBeInTheDocument();
    expect(screen.getByText('Start building a workflow.')).toBeInTheDocument();

    const actions = within(workflowStage as HTMLElement).getByRole('toolbar', { name: 'Workflow actions' });
    expect(within(actions).getByRole('button', { name: 'Add step' })).toBeInTheDocument();
    expect(within(actions).getByRole('button', { name: 'Save workflow' })).toBeInTheDocument();
    expect(screen.queryByRole('textbox', { name: 'Workflow name' })).not.toBeInTheDocument();

    fireEvent.click(within(library).getByRole('button', { name: 'Expand workflow library' }));

    expect(library).toHaveAttribute('data-state', 'expanded');
    expect(library).toHaveClass('stage-panel-expanded');
    expect(screen.queryByRole('toolbar', { name: 'Workflow actions' })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Workflows' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Morning prep' })).toBeInTheDocument();
    expect(window.localStorage.getItem('geist.workflowLibraryState')).toBe('expanded');

    const search = within(library).getByRole('searchbox');
    fireEvent.change(search, { target: { value: 'missing' } });
    expect(screen.queryByRole('link', { name: 'Morning prep' })).not.toBeInTheDocument();
    expect(screen.getByText('No matching workflows')).toBeInTheDocument();

    fireEvent.change(search, { target: { value: 'morning' } });

    fireEvent.click(screen.getByRole('button', { name: 'Rename Morning prep' }));
    const nameInput = screen.getByRole('textbox', { name: 'Workflow name' });
    fireEvent.change(nameInput, { target: { value: '  Morning routine  ' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save workflow name' }));
    });

    expect(mockUpdateWorkflow).toHaveBeenCalledWith(7, { name: 'Morning routine' });
    expect(screen.queryByRole('textbox', { name: 'Workflow name' })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('link', { name: 'Morning prep' }));

    expect(library).toHaveAttribute('data-state', 'minimized');
    expect(screen.queryByRole('heading', { name: 'Workflows' })).not.toBeInTheDocument();
    expect(window.localStorage.getItem('geist.workflowLibraryState')).toBe('minimized');
  });
});


it('allows draft saves, blocks unavailable steps and displays server rejections after correction', async () => {
  window.localStorage.clear();
  const alert = jest.spyOn(window, 'alert').mockImplementation(() => {});
  mockGetWorkflow.mockResolvedValue({
    name: 'Draft', steps: [
      { step_id: 1, step_name: 'Publish', step_type: 'adapter', display_y: 90 },
      { step_id: 2, step_name: 'Collect', step_type: 'trigger', display_y: 0 },
    ],
  });
  mockUpdateWorkflow.mockResolvedValue({ workflow_id: 7 });
  const view = () => (
    <MemoryRouter initialEntries={['/workflows/7']}>
      <Routes><Route path="/workflows/:workflowId" element={<WorkflowBuilder />} /></Routes>
    </MemoryRouter>
  );
  const { rerender } = render(view());
  expect(await screen.findByRole('alert')).toHaveTextContent('Publish (adapter)');
  expect(screen.getAllByRole('listitem')[0]).toHaveTextContent('Collect');
  const run = screen.getByRole('button', { name: 'Run workflow' });
  expect(run).toBeDisabled();
  fireEvent.click(run);
  expect(mockRunWorkflow).not.toHaveBeenCalled();
  fireEvent.click(screen.getByLabelText('Save workflow'));
  await act(async () => {});
  expect(mockUpdateWorkflow).toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Publish' }));
  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'custom' } });
  fireEvent.click(screen.getByText('Update'));
  expect(run).toBeDisabled();
  fireEvent.click(screen.getByLabelText('Save workflow'));
  await act(async () => {});
  expect(run).toBeEnabled();
  fireEvent.click(run);
  mockRunWorkflow.mockResolvedValueOnce(null);
  fireEvent.click(within(screen.getByRole('dialog')).getByText('Run'));
  mockError = 'Execution is unavailable for Publish (llm).';
  rerender(view());
  expect(screen.getByRole('alert')).toHaveTextContent('Publish (llm)');
  expect(screen.queryByText('completed')).not.toBeInTheDocument();
  mockError = null;
  mockRunWorkflow.mockResolvedValueOnce({ status: 'completed' });
  fireEvent.click(within(screen.getByRole('dialog')).getByText('Run'));
  await act(async () => {});
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  alert.mockRestore();
});
