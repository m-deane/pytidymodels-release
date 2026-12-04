/**
 * Which workflow store the recipe components work on.
 *
 * The recipe builder, the recipe grid builder and their panels read and write
 * recipes through a workflow store. By default that is the app's
 * `useWorkflowStore` (the workflow builder). A page that wants the same
 * components on state of its own wraps them in
 * `<WorkflowStoreContext.Provider value={store}>` with a store from
 * `createScopedWorkflowStore()`; everything below the provider then reads and
 * writes that store and never the builder's.
 */
import { createContext, useContext } from 'react';
import { useWorkflowStore, type WorkflowState, type WorkflowStoreHook } from './workflowStore';

export const WorkflowStoreContext = createContext<WorkflowStoreHook>(useWorkflowStore);

/** The workflow store in scope: subscribe to all of it, or to a selected slice. */
export function useScopedWorkflowStore(): WorkflowState;
export function useScopedWorkflowStore<T>(selector: (state: WorkflowState) => T): T;
export function useScopedWorkflowStore<T>(selector?: (state: WorkflowState) => T): T | WorkflowState {
  const useStore = useContext(WorkflowStoreContext);
  // An omitted selector subscribes to the whole state, as `useStore()` does.
  return useStore(selector as (state: WorkflowState) => T | WorkflowState);
}

/** The store in scope itself, for `getState()` reads and writes inside handlers. */
export function useScopedWorkflowStoreApi(): WorkflowStoreHook {
  return useContext(WorkflowStoreContext);
}
