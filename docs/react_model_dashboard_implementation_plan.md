# React Model Health Dashboard - Implementation Plan

## Executive Summary

This document provides a detailed implementation plan for building the React Model Health Dashboard application. The plan is organized into **10 phases** spanning approximately **10-12 weeks**, with clear milestones, task breakdowns, dependencies, and acceptance criteria.

---

## Project Structure Overview

```
py-tidymodels-dashboard/
├── frontend/                 # React application
├── backend/                  # FastAPI server
├── shared/                   # Shared types/schemas
└── docker/                   # Docker configuration
```

---

## Phase 1: Project Foundation & Infrastructure

**Duration:** Week 1
**Goal:** Set up development environment, project scaffolding, and core infrastructure

### 1.1 Frontend Setup

#### Task 1.1.1: Initialize React Project
```bash
# Commands to execute
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install
```

**Files to create:**
- `frontend/package.json` - Dependencies configuration
- `frontend/tsconfig.json` - TypeScript configuration
- `frontend/vite.config.ts` - Vite build configuration

**Dependencies to install:**
```json
{
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "react-router-dom": "^6.20.0",
    "zustand": "^4.4.0",
    "@tanstack/react-query": "^5.0.0",
    "react-hook-form": "^7.48.0",
    "zod": "^3.22.0",
    "@hookform/resolvers": "^3.3.0",
    "plotly.js": "^2.27.0",
    "react-plotly.js": "^2.6.0",
    "@dnd-kit/core": "^6.1.0",
    "@dnd-kit/sortable": "^8.0.0",
    "framer-motion": "^10.16.0",
    "lucide-react": "^0.294.0",
    "axios": "^1.6.0",
    "clsx": "^2.0.0",
    "date-fns": "^2.30.0"
  },
  "devDependencies": {
    "@types/react": "^18.2.0",
    "@types/react-dom": "^18.2.0",
    "@types/plotly.js": "^2.12.0",
    "tailwindcss": "^3.3.0",
    "postcss": "^8.4.0",
    "autoprefixer": "^10.4.0",
    "@vitejs/plugin-react": "^4.2.0",
    "typescript": "^5.3.0",
    "vitest": "^1.0.0",
    "@testing-library/react": "^14.1.0"
  }
}
```

#### Task 1.1.2: Configure Tailwind CSS
**Files to create:**
- `frontend/tailwind.config.js`
- `frontend/postcss.config.js`
- `frontend/src/index.css`

```javascript
// tailwind.config.js
/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        emerald: {
          950: '#022c22',
          900: '#064e3b',
          800: '#065f46',
          700: '#047857',
          600: '#059669',
          500: '#10b981',
          400: '#34d399',
          300: '#6ee7b7',
        },
        slate: {
          950: '#020617',
          900: '#0f172a',
          800: '#1e293b',
          700: '#334155',
          600: '#475569',
          500: '#64748b',
          400: '#94a3b8',
          300: '#cbd5e1',
          200: '#e2e8f0',
        },
      },
    },
  },
  plugins: [],
};
```

#### Task 1.1.3: Create Theme System
**Files to create:**
- `frontend/src/styles/theme.css` - CSS custom properties
- `frontend/src/store/themeStore.ts` - Theme state management
- `frontend/src/hooks/useTheme.ts` - Theme hook

```css
/* theme.css */
:root {
  /* Dark theme (default) */
  --bg-primary: #0f172a;
  --bg-secondary: #1e293b;
  --bg-tertiary: #334155;
  --text-primary: #e2e8f0;
  --text-secondary: #94a3b8;
  --text-muted: #64748b;
  --border-primary: #334155;
  --border-secondary: #475569;
  --accent-primary: #10b981;
  --accent-secondary: #059669;
  --accent-hover: #34d399;
}

[data-theme='light'] {
  --bg-primary: #f8fafc;
  --bg-secondary: #ffffff;
  --bg-tertiary: #f1f5f9;
  --text-primary: #1e293b;
  --text-secondary: #475569;
  --text-muted: #64748b;
  --border-primary: #e2e8f0;
  --border-secondary: #cbd5e1;
  --accent-primary: #059669;
  --accent-secondary: #047857;
  --accent-hover: #10b981;
}
```

#### Task 1.1.4: Set Up Project Structure
**Directories to create:**
```
frontend/src/
├── components/
│   ├── ui/
│   ├── layout/
│   ├── workflow-builder/
│   ├── dashboard/
│   └── charts/
├── hooks/
├── store/
├── api/
├── types/
├── utils/
└── pages/
```

### 1.2 Backend Setup

#### Task 1.2.1: Initialize FastAPI Project
**Files to create:**
- `backend/requirements.txt`
- `backend/main.py`
- `backend/config.py`

```python
# requirements.txt
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
python-multipart>=0.0.6
pydantic>=2.5.0
pandas>=2.0.0
numpy>=1.25.0
websockets>=12.0
aiofiles>=23.2.0
python-jose>=3.3.0

# py-tidymodels (install from local)
-e ../
```

#### Task 1.2.2: Create Backend Structure
**Directories to create:**
```
backend/
├── api/
│   ├── routes/
│   └── schemas/
├── services/
├── core/
└── tests/
```

#### Task 1.2.3: Configure CORS and Middleware
**File:** `backend/main.py`
```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="py-tidymodels Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### 1.3 Development Infrastructure

#### Task 1.3.1: Docker Configuration
**Files to create:**
- `docker/docker-compose.yml`
- `docker/Dockerfile.frontend`
- `docker/Dockerfile.backend`

#### Task 1.3.2: Environment Configuration
**Files to create:**
- `frontend/.env.development`
- `frontend/.env.production`
- `backend/.env`

### Phase 1 Deliverables Checklist
- [ ] React project initialized with Vite + TypeScript
- [ ] Tailwind CSS configured with custom theme
- [ ] Theme toggle working (dark/light)
- [ ] FastAPI backend running with CORS
- [ ] Both servers communicating
- [ ] Docker compose for local development
- [ ] Git repository with initial commit

---

## Phase 2: Core UI Components

**Duration:** Week 1-2
**Goal:** Build reusable UI component library matching emerald theme

### 2.1 Base Components

#### Task 2.1.1: Button Component
**File:** `frontend/src/components/ui/Button.tsx`

```typescript
interface ButtonProps {
  variant: 'primary' | 'secondary' | 'outline' | 'ghost' | 'danger';
  size: 'sm' | 'md' | 'lg';
  loading?: boolean;
  disabled?: boolean;
  leftIcon?: React.ReactNode;
  rightIcon?: React.ReactNode;
  children: React.ReactNode;
  onClick?: () => void;
}
```

**Variants:**
- Primary: Emerald background, white text
- Secondary: Slate background, slate text
- Outline: Transparent with emerald border
- Ghost: Transparent, emerald text on hover
- Danger: Red background for destructive actions

#### Task 2.1.2: Card Component
**File:** `frontend/src/components/ui/Card.tsx`

```typescript
interface CardProps {
  title?: string;
  subtitle?: string;
  collapsible?: boolean;
  defaultCollapsed?: boolean;
  headerActions?: React.ReactNode;
  className?: string;
  children: React.ReactNode;
}
```

**Features:**
- Emerald header bar (card-header-green style)
- Collapse/expand animation
- Header action buttons slot

#### Task 2.1.3: Form Components
**Files to create:**
- `frontend/src/components/ui/Input.tsx`
- `frontend/src/components/ui/Select.tsx`
- `frontend/src/components/ui/Checkbox.tsx`
- `frontend/src/components/ui/RadioGroup.tsx`
- `frontend/src/components/ui/Slider.tsx`
- `frontend/src/components/ui/Switch.tsx`

#### Task 2.1.4: Dropdown Component
**File:** `frontend/src/components/ui/Dropdown.tsx`

```typescript
interface DropdownProps<T> {
  options: Array<{ label: string; value: T; disabled?: boolean }>;
  value: T | T[];
  onChange: (value: T | T[]) => void;
  multiple?: boolean;
  searchable?: boolean;
  placeholder?: string;
  disabled?: boolean;
}
```

#### Task 2.1.5: DataTable Component
**File:** `frontend/src/components/ui/DataTable.tsx`

```typescript
interface DataTableProps<T> {
  columns: Array<{
    key: keyof T;
    header: string;
    width?: string;
    sortable?: boolean;
    render?: (value: any, row: T) => React.ReactNode;
  }>;
  data: T[];
  selectable?: boolean;
  selectedRows?: number[];
  onSelectionChange?: (indices: number[]) => void;
  pagination?: boolean;
  pageSize?: number;
  sortable?: boolean;
  filterable?: boolean;
  loading?: boolean;
  emptyMessage?: string;
}
```

**Features:**
- Sortable columns
- Row selection (single/multi)
- Pagination
- Column filtering
- Loading state
- Emerald header styling

#### Task 2.1.6: Modal Component
**File:** `frontend/src/components/ui/Modal.tsx`

```typescript
interface ModalProps {
  isOpen: boolean;
  onClose: () => void;
  title: string;
  size?: 'sm' | 'md' | 'lg' | 'xl' | 'fullscreen';
  children: React.ReactNode;
  footer?: React.ReactNode;
}
```

#### Task 2.1.7: Toast/Notification System
**File:** `frontend/src/components/ui/Toast.tsx`
**File:** `frontend/src/hooks/useToast.ts`

```typescript
interface ToastOptions {
  type: 'success' | 'error' | 'warning' | 'info';
  title: string;
  message?: string;
  duration?: number;
}
```

### 2.2 Layout Components

#### Task 2.2.1: Header Component
**File:** `frontend/src/components/layout/Header.tsx`

**Features:**
- Logo and title
- "Powered by py-tidymodels" subtitle
- Theme toggle (moon/sun icons)
- Brand badge

#### Task 2.2.2: TabNav Component
**File:** `frontend/src/components/layout/TabNav.tsx`

```typescript
interface TabNavProps {
  tabs: Array<{ id: string; label: string; icon?: React.ReactNode }>;
  activeTab: string;
  onChange: (tabId: string) => void;
}
```

#### Task 2.2.3: Sidebar Component
**File:** `frontend/src/components/layout/Sidebar.tsx`

**For Workflow Builder:**
- Collapsible navigation
- Step progress indicator
- Quick actions

#### Task 2.2.4: PageLayout Component
**File:** `frontend/src/components/layout/PageLayout.tsx`

```typescript
interface PageLayoutProps {
  header?: React.ReactNode;
  sidebar?: React.ReactNode;
  children: React.ReactNode;
}
```

### 2.3 Utility Components

#### Task 2.3.1: Loading States
**Files to create:**
- `frontend/src/components/ui/Spinner.tsx`
- `frontend/src/components/ui/Skeleton.tsx`
- `frontend/src/components/ui/ProgressBar.tsx`

#### Task 2.3.2: Empty States
**File:** `frontend/src/components/ui/EmptyState.tsx`

#### Task 2.3.3: Error Boundary
**File:** `frontend/src/components/ui/ErrorBoundary.tsx`

### Phase 2 Deliverables Checklist
- [ ] All base UI components implemented
- [ ] Storybook or component documentation
- [ ] Components match emerald dark/light themes
- [ ] Responsive design verified
- [ ] Accessibility (ARIA) attributes added
- [ ] Unit tests for each component

---

## Phase 3: Data Source & Upload

**Duration:** Week 2-3
**Goal:** Implement data upload, preview, and column configuration

### 3.1 Backend: Data Endpoints

#### Task 3.1.1: File Upload Endpoint
**File:** `backend/api/routes/data.py`

```python
@router.post("/upload")
async def upload_file(file: UploadFile) -> DataUploadResponse:
    """
    Upload CSV or Parquet file.
    Returns: file_id, preview data, column info
    """
    pass

@router.get("/preview/{file_id}")
async def get_preview(file_id: str, rows: int = 100) -> DataPreviewResponse:
    """Get data preview with statistics."""
    pass

@router.post("/analyze/{file_id}")
async def analyze_columns(file_id: str) -> ColumnAnalysisResponse:
    """Analyze columns and suggest types/roles."""
    pass
```

#### Task 3.1.2: Pydantic Schemas
**File:** `backend/api/schemas/data.py`

```python
class ColumnInfo(BaseModel):
    name: str
    dtype: str
    nullable: bool
    unique_count: int
    sample_values: list[Any]
    suggested_role: str | None  # outcome, predictor, date, group, id

class DataUploadResponse(BaseModel):
    file_id: str
    filename: str
    rows: int
    columns: list[ColumnInfo]
    preview: list[dict]

class ColumnRolesRequest(BaseModel):
    outcome: str
    date: str | None
    group: str | None
    id_column: str | None
    predictors: list[str]
```

#### Task 3.1.3: Data Service
**File:** `backend/services/data_service.py`

```python
class DataService:
    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        self.cache: dict[str, pd.DataFrame] = {}

    async def save_upload(self, file: UploadFile) -> str:
        """Save uploaded file and return file_id."""
        pass

    def load_data(self, file_id: str) -> pd.DataFrame:
        """Load data from storage."""
        pass

    def analyze_columns(self, df: pd.DataFrame) -> list[ColumnInfo]:
        """Analyze columns and suggest roles."""
        pass

    def get_preview(self, file_id: str, rows: int) -> dict:
        """Get data preview."""
        pass
```

#### Task 3.1.4: Sample Datasets Endpoint
**File:** `backend/api/routes/data.py`

```python
@router.get("/samples")
async def list_samples() -> list[SampleDataset]:
    """List available sample datasets."""
    return [
        SampleDataset(name="Air Passengers", description="Monthly airline passengers"),
        SampleDataset(name="M5 Sales", description="Walmart sales data"),
        SampleDataset(name="Energy Demand", description="Hourly energy consumption"),
    ]

@router.post("/samples/{name}/load")
async def load_sample(name: str) -> DataUploadResponse:
    """Load a sample dataset."""
    pass
```

### 3.2 Frontend: Data Source Panel

#### Task 3.2.1: File Upload Component
**File:** `frontend/src/components/workflow-builder/DataSourcePanel.tsx`

```typescript
interface DataSourcePanelProps {
  onDataLoaded: (fileId: string, columns: ColumnInfo[]) => void;
}
```

**Features:**
- Drag-and-drop zone
- File type validation (CSV, Parquet)
- Upload progress indicator
- Recent files dropdown
- Sample datasets dropdown

#### Task 3.2.2: Data Preview Component
**File:** `frontend/src/components/workflow-builder/DataPreview.tsx`

```typescript
interface DataPreviewProps {
  fileId: string;
  maxRows?: number;
}
```

**Features:**
- Scrollable data table
- Column type indicators
- Row count display
- Basic statistics tooltip

#### Task 3.2.3: Column Roles Configuration
**File:** `frontend/src/components/workflow-builder/ColumnRoles.tsx`

```typescript
interface ColumnRolesProps {
  columns: ColumnInfo[];
  roles: ColumnRoles;
  onChange: (roles: ColumnRoles) => void;
}

interface ColumnRoles {
  outcome: string;
  date: string | null;
  group: string | null;
  id: string | null;
  predictors: string[];
}
```

**Features:**
- Dropdown for outcome selection
- Dropdown for date column
- Optional group/ID columns
- Checkbox list for predictors
- "Select All" / "Auto-detect" buttons

#### Task 3.2.4: Train/Test Split Configuration
**File:** `frontend/src/components/workflow-builder/TrainTestSplit.tsx`

```typescript
interface TrainTestSplitProps {
  dateColumn: string | null;
  dateRange: [Date, Date];
  config: SplitConfig;
  onChange: (config: SplitConfig) => void;
}

interface SplitConfig {
  type: 'time' | 'random' | 'grouped';
  trainProportion: number;
  trainEndDate?: string;
}
```

**Features:**
- Split type radio buttons
- Slider for proportion
- Date picker for time-based splits
- Visual split preview bar
- Row count display

### 3.3 State Management

#### Task 3.3.1: Workflow Store
**File:** `frontend/src/store/workflowStore.ts`

```typescript
interface WorkflowState {
  // Data source
  fileId: string | null;
  columns: ColumnInfo[];
  columnRoles: ColumnRoles;
  splitConfig: SplitConfig;

  // Actions
  setFileId: (id: string) => void;
  setColumns: (columns: ColumnInfo[]) => void;
  setColumnRoles: (roles: ColumnRoles) => void;
  setSplitConfig: (config: SplitConfig) => void;
  reset: () => void;
}

export const useWorkflowStore = create<WorkflowState>((set) => ({
  // Implementation
}));
```

### 3.4 API Client

#### Task 3.4.1: Data API Client
**File:** `frontend/src/api/data.ts`

```typescript
export const dataApi = {
  upload: async (file: File): Promise<DataUploadResponse> => {},
  getPreview: async (fileId: string, rows?: number): Promise<DataPreviewResponse> => {},
  analyzeColumns: async (fileId: string): Promise<ColumnAnalysisResponse> => {},
  listSamples: async (): Promise<SampleDataset[]> => {},
  loadSample: async (name: string): Promise<DataUploadResponse> => {},
};
```

### Phase 3 Deliverables Checklist
- [ ] File upload working (CSV, Parquet)
- [ ] Data preview displaying correctly
- [ ] Column analysis with type detection
- [ ] Column role configuration UI
- [ ] Train/test split configuration
- [ ] Sample datasets loading
- [ ] State persisted in Zustand
- [ ] Integration tests passing

---

## Phase 4: Recipe Builder

**Duration:** Week 3-4
**Goal:** Implement visual recipe building with all 80+ steps

### 4.1 Backend: Recipe Endpoints

#### Task 4.1.1: Recipe Steps Registry
**File:** `backend/api/routes/recipes.py`

```python
@router.get("/steps")
async def list_steps() -> list[StepDefinition]:
    """List all available recipe steps with parameters."""
    pass

@router.get("/steps/{step_type}/schema")
async def get_step_schema(step_type: str) -> StepSchema:
    """Get parameter schema for a step type."""
    pass

@router.post("/validate")
async def validate_recipe(recipe: RecipeConfig) -> ValidationResult:
    """Validate recipe configuration."""
    pass

@router.post("/preview")
async def preview_recipe(
    file_id: str,
    recipe: RecipeConfig,
    rows: int = 100
) -> RecipePreviewResponse:
    """Preview recipe output on data."""
    pass

@router.get("/templates")
async def list_templates() -> list[RecipeTemplate]:
    """List recipe templates."""
    pass
```

#### Task 4.1.2: Step Definitions
**File:** `backend/services/recipe_service.py`

```python
STEP_DEFINITIONS = {
    # Imputation
    "step_impute_mean": {
        "category": "Imputation",
        "description": "Impute missing values with column mean",
        "params": {
            "columns": {"type": "column_selector", "required": True},
        },
    },
    "step_impute_median": {
        "category": "Imputation",
        "description": "Impute missing values with column median",
        "params": {
            "columns": {"type": "column_selector", "required": True},
        },
    },
    "step_impute_knn": {
        "category": "Imputation",
        "description": "Impute missing values using k-nearest neighbors",
        "params": {
            "columns": {"type": "column_selector", "required": True},
            "neighbors": {"type": "integer", "default": 5, "min": 1, "max": 50},
        },
    },
    # ... 80+ more steps
}
```

#### Task 4.1.3: Recipe Validation Service
**File:** `backend/services/recipe_service.py`

```python
class RecipeService:
    def validate_recipe(self, recipe: RecipeConfig, columns: list[str]) -> ValidationResult:
        """Validate recipe configuration against data columns."""
        pass

    def build_recipe(self, recipe: RecipeConfig) -> Recipe:
        """Build py_recipes.Recipe from configuration."""
        pass

    def preview_recipe(self, recipe: Recipe, df: pd.DataFrame, rows: int) -> pd.DataFrame:
        """Apply recipe and return preview."""
        pass
```

### 4.2 Frontend: Recipe Builder Components

#### Task 4.2.1: Recipe Builder Container
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/RecipeBuilder.tsx`

```typescript
interface RecipeBuilderProps {
  columns: ColumnInfo[];
  recipes: RecipeConfig[];
  onChange: (recipes: RecipeConfig[]) => void;
}
```

**Layout:**
- Left panel: Step Palette (collapsible categories)
- Center panel: Recipe Pipeline (drag-and-drop)
- Right panel: Step Configuration (when step selected)
- Bottom panel: Live Preview

#### Task 4.2.2: Step Palette
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/StepPalette.tsx`

```typescript
interface StepPaletteProps {
  steps: StepDefinition[];
  searchQuery: string;
  onSearchChange: (query: string) => void;
  onStepDrag: (stepType: string) => void;
}
```

**Categories to display:**
```typescript
const STEP_CATEGORIES = [
  { id: 'imputation', label: 'Imputation', icon: '🔧' },
  { id: 'normalization', label: 'Normalization', icon: '📊' },
  { id: 'encoding', label: 'Encoding', icon: '🏷️' },
  { id: 'feature_engineering', label: 'Feature Engineering', icon: '⚙️' },
  { id: 'dimension_reduction', label: 'Dimension Reduction', icon: '📉' },
  { id: 'time_series', label: 'Time Series', icon: '📈' },
  { id: 'feature_selection', label: 'Feature Selection', icon: '🎯' },
  { id: 'transformations', label: 'Transformations', icon: '🔄' },
  { id: 'filters', label: 'Filters', icon: '🔍' },
  { id: 'financial', label: 'Financial', icon: '💰' },
];
```

#### Task 4.2.3: Recipe Pipeline
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/RecipePipeline.tsx`

```typescript
interface RecipePipelineProps {
  steps: ConfiguredStep[];
  selectedStepIndex: number | null;
  onStepSelect: (index: number) => void;
  onStepRemove: (index: number) => void;
  onStepReorder: (fromIndex: number, toIndex: number) => void;
  onStepAdd: (step: ConfiguredStep, index?: number) => void;
}

interface ConfiguredStep {
  id: string;
  type: string;
  columns: ColumnSelector;
  params: Record<string, any>;
  isValid: boolean;
  errors?: string[];
}
```

**Features:**
- Vertical flow layout with connectors
- Drag-and-drop reordering (@dnd-kit)
- Drop zone between steps
- Step validation indicators
- Remove button on each step

#### Task 4.2.4: Step Card
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/StepCard.tsx`

```typescript
interface StepCardProps {
  step: ConfiguredStep;
  index: number;
  isSelected: boolean;
  isDragging: boolean;
  onSelect: () => void;
  onRemove: () => void;
}
```

**Visual elements:**
- Step number badge
- Step type name
- Column selector summary
- Parameter summary
- Validation status icon
- Configure/Remove buttons

#### Task 4.2.5: Step Configuration Modal
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/StepConfigModal.tsx`

```typescript
interface StepConfigModalProps {
  step: ConfiguredStep;
  stepDefinition: StepDefinition;
  availableColumns: ColumnInfo[];
  onSave: (step: ConfiguredStep) => void;
  onClose: () => void;
}
```

**Features:**
- Dynamic form based on step schema
- Column selector component
- Parameter inputs (number, string, select, etc.)
- Validation messages
- Preview of changes

#### Task 4.2.6: Column Selector Component
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/ColumnSelector.tsx`

```typescript
interface ColumnSelectorProps {
  value: ColumnSelector;
  availableColumns: ColumnInfo[];
  onChange: (selector: ColumnSelector) => void;
}

type ColumnSelector =
  | { type: 'all_predictors' }
  | { type: 'all_numeric' }
  | { type: 'all_nominal' }
  | { type: 'starts_with'; prefix: string }
  | { type: 'ends_with'; suffix: string }
  | { type: 'contains'; pattern: string }
  | { type: 'specific'; columns: string[] };
```

**UI:**
- Type selector dropdown
- Dynamic input based on type
- Column preview/chips

#### Task 4.2.7: Live Preview Panel
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/LivePreview.tsx`

```typescript
interface LivePreviewProps {
  fileId: string;
  recipe: RecipeConfig;
  enabled: boolean;
}
```

**Features:**
- Auto-refresh on recipe change (debounced)
- Shows transformed data preview
- Column diff (added/removed columns)
- Error display

#### Task 4.2.8: Recipe Templates
**File:** `frontend/src/components/workflow-builder/RecipeBuilder/RecipeTemplates.tsx`

```typescript
const RECIPE_TEMPLATES: RecipeTemplate[] = [
  {
    id: 'basic_preprocessing',
    name: 'Basic Preprocessing',
    description: 'Impute missing values and normalize numeric columns',
    steps: [
      { type: 'step_impute_median', columns: { type: 'all_numeric' }, params: {} },
      { type: 'step_normalize', columns: { type: 'all_numeric' }, params: {} },
    ],
  },
  {
    id: 'time_series_features',
    name: 'Time Series Features',
    description: 'Add lag features and date components',
    steps: [
      { type: 'step_lag', columns: { type: 'all_outcomes' }, params: { lag: [1, 7, 14] } },
      { type: 'step_date', columns: { type: 'specific', columns: ['date'] }, params: {} },
    ],
  },
  // ... more templates
];
```

### 4.3 State Management

#### Task 4.3.1: Extend Workflow Store
**File:** `frontend/src/store/workflowStore.ts`

```typescript
interface WorkflowState {
  // ... existing state

  // Recipes
  recipes: RecipeConfig[];
  activeRecipeIndex: number;

  // Actions
  addRecipe: (recipe: RecipeConfig) => void;
  updateRecipe: (index: number, recipe: RecipeConfig) => void;
  removeRecipe: (index: number) => void;
  setActiveRecipe: (index: number) => void;
  addStepToRecipe: (recipeIndex: number, step: ConfiguredStep) => void;
  updateStep: (recipeIndex: number, stepIndex: number, step: ConfiguredStep) => void;
  removeStep: (recipeIndex: number, stepIndex: number) => void;
  reorderSteps: (recipeIndex: number, fromIndex: number, toIndex: number) => void;
}
```

### Phase 4 Deliverables Checklist
- [ ] All 80+ steps registered with schemas
- [ ] Step palette with search and categories
- [ ] Drag-and-drop recipe pipeline
- [ ] Step configuration modal working
- [ ] Column selector component
- [ ] Live preview updating
- [ ] Recipe templates available
- [ ] Multiple recipes support
- [ ] Validation working end-to-end
- [ ] Integration tests passing

---

## Phase 5: Model Builder

**Duration:** Week 4-5
**Goal:** Implement model selection and configuration with tune() support

### 5.1 Backend: Model Endpoints

#### Task 5.1.1: Model Registry Endpoint
**File:** `backend/api/routes/models.py`

```python
@router.get("/")
async def list_models() -> list[ModelDefinition]:
    """List all available models with metadata."""
    pass

@router.get("/{model_type}")
async def get_model_info(model_type: str) -> ModelDefinition:
    """Get detailed model information."""
    pass

@router.get("/{model_type}/engines")
async def list_engines(model_type: str) -> list[EngineInfo]:
    """List available engines for a model type."""
    pass

@router.get("/{model_type}/params")
async def get_model_params(model_type: str, engine: str) -> list[ParamDefinition]:
    """Get parameter definitions for model+engine combination."""
    pass

@router.post("/validate")
async def validate_model(model: ModelConfig) -> ValidationResult:
    """Validate model configuration."""
    pass
```

#### Task 5.1.2: Model Definitions
**File:** `backend/services/model_service.py`

```python
MODEL_DEFINITIONS = {
    "linear_reg": {
        "category": "Linear & GLM",
        "description": "Linear regression model",
        "engines": ["sklearn", "statsmodels"],
        "icon": "📈",
        "params": {
            "penalty": {"type": "select", "options": ["none", "l1", "l2", "elasticnet"]},
            "mixture": {"type": "float", "min": 0, "max": 1, "tunable": True},
        },
    },
    "boost_tree": {
        "category": "Gradient Boosting",
        "description": "Gradient boosted trees",
        "engines": ["xgboost", "lightgbm", "catboost"],
        "icon": "🚀",
        "params": {
            "trees": {"type": "integer", "min": 1, "max": 5000, "default": 500, "tunable": True},
            "tree_depth": {"type": "integer", "min": 1, "max": 20, "default": 6, "tunable": True},
            "learn_rate": {"type": "float", "min": 0.001, "max": 1.0, "default": 0.1, "tunable": True, "scale": "log"},
            "min_n": {"type": "integer", "min": 1, "max": 100, "default": 1, "tunable": True},
            "loss_reduction": {"type": "float", "min": 0, "max": 10, "default": 0},
            "sample_size": {"type": "float", "min": 0.1, "max": 1.0, "default": 1.0},
        },
    },
    # ... 32 total models
}
```

### 5.2 Frontend: Model Builder Components

#### Task 5.2.1: Model Builder Container
**File:** `frontend/src/components/workflow-builder/ModelBuilder/ModelBuilder.tsx`

```typescript
interface ModelBuilderProps {
  models: ModelConfig[];
  onChange: (models: ModelConfig[]) => void;
}
```

**Layout:**
- Top: Model Gallery (grid of model cards)
- Bottom: Selected Models list with configuration

#### Task 5.2.2: Model Gallery
**File:** `frontend/src/components/workflow-builder/ModelBuilder/ModelGallery.tsx`

```typescript
interface ModelGalleryProps {
  models: ModelDefinition[];
  onModelAdd: (modelType: string, engine: string) => void;
}
```

**Categories:**
- Linear & GLM
- Tree-Based
- Gradient Boosting
- SVM & Instance-Based
- Time Series
- Neural Networks
- Hybrid & Ensemble
- Bayesian

#### Task 5.2.3: Model Card
**File:** `frontend/src/components/workflow-builder/ModelBuilder/ModelCard.tsx`

```typescript
interface ModelCardProps {
  model: ModelDefinition;
  onAdd: (engine: string) => void;
}
```

**Visual elements:**
- Model icon
- Model name
- Engine badges
- Description on hover
- Add button (with engine dropdown if multiple)

#### Task 5.2.4: Selected Model List
**File:** `frontend/src/components/workflow-builder/ModelBuilder/SelectedModelList.tsx`

```typescript
interface SelectedModelListProps {
  models: ModelConfig[];
  onConfigure: (index: number) => void;
  onRemove: (index: number) => void;
}
```

#### Task 5.2.5: Model Configuration Panel
**File:** `frontend/src/components/workflow-builder/ModelBuilder/ModelConfigPanel.tsx`

```typescript
interface ModelConfigPanelProps {
  model: ModelConfig;
  definition: ModelDefinition;
  onChange: (model: ModelConfig) => void;
  onClose: () => void;
}
```

**Features:**
- Dynamic parameter form
- Fixed vs Tune toggle for each param
- Tune range inputs (min, max, scale)
- Grid size estimate
- Engine selector

#### Task 5.2.6: Tune Parameter Input
**File:** `frontend/src/components/workflow-builder/ModelBuilder/TuneParamInput.tsx`

```typescript
interface TuneParamInputProps {
  param: ParamDefinition;
  value: ParamValue;
  onChange: (value: ParamValue) => void;
}

type ParamValue =
  | { type: 'fixed'; value: any }
  | { type: 'tune'; range: [number, number]; scale?: 'linear' | 'log' };
```

**UI:**
- Toggle switch: Fixed / Tune
- Fixed: Single input
- Tune: Range inputs + scale selector

### 5.3 State Management

#### Task 5.3.1: Extend Workflow Store
```typescript
interface WorkflowState {
  // ... existing state

  // Models
  models: ModelConfig[];
  activeModelIndex: number | null;

  // Actions
  addModel: (model: ModelConfig) => void;
  updateModel: (index: number, model: ModelConfig) => void;
  removeModel: (index: number) => void;
  setActiveModel: (index: number | null) => void;
}
```

### Phase 5 Deliverables Checklist
- [ ] All 32 models registered with definitions
- [ ] Model gallery with categories
- [ ] Engine selection working
- [ ] Parameter configuration UI
- [ ] Tune() toggle for tunable params
- [ ] Grid size estimation
- [ ] Multiple models support
- [ ] Validation working
- [ ] Integration tests passing

---

## Phase 6: Workflow Assembly & Execution

**Duration:** Week 5-6
**Goal:** Implement WorkflowSet assembly and async execution with progress tracking

### 6.1 Backend: Workflow Endpoints

#### Task 6.1.1: Workflow Assembly Endpoint
**File:** `backend/api/routes/workflow.py`

```python
@router.post("/validate")
async def validate_workflow(workflow: WorkflowConfig) -> ValidationResult:
    """Validate complete workflow configuration."""
    pass

@router.post("/estimate")
async def estimate_runtime(workflow: WorkflowConfig) -> RuntimeEstimate:
    """Estimate workflow runtime."""
    pass

@router.post("/run")
async def run_workflow(workflow: WorkflowConfig) -> JobResponse:
    """Start workflow execution. Returns job_id."""
    pass

@router.get("/status/{job_id}")
async def get_status(job_id: str) -> JobStatus:
    """Get job execution status."""
    pass

@router.delete("/cancel/{job_id}")
async def cancel_job(job_id: str) -> CancelResponse:
    """Cancel running job."""
    pass

@router.websocket("/progress/{job_id}")
async def workflow_progress(websocket: WebSocket, job_id: str):
    """WebSocket for real-time progress updates."""
    pass
```

#### Task 6.1.2: Workflow Execution Service
**File:** `backend/services/workflow_service.py`

```python
class WorkflowService:
    def __init__(self):
        self.jobs: dict[str, JobInfo] = {}

    async def start_job(self, workflow: WorkflowConfig) -> str:
        """Start workflow execution in background."""
        job_id = str(uuid.uuid4())
        asyncio.create_task(self._execute_workflow(job_id, workflow))
        return job_id

    async def _execute_workflow(self, job_id: str, workflow: WorkflowConfig):
        """Execute workflow and update progress."""
        pass

    def build_workflow_set(self, workflow: WorkflowConfig) -> WorkflowSet:
        """Build py_workflowsets.WorkflowSet from config."""
        pass

    def build_cv(self, cv_config: CVConfig) -> TimeSeriesCV:
        """Build cross-validation object."""
        pass
```

#### Task 6.1.3: Progress Tracking
**File:** `backend/core/progress.py`

```python
class ProgressTracker:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self.total_workflows = 0
        self.completed_workflows = 0
        self.current_workflow = None
        self.current_fold = 0
        self.total_folds = 0
        self.logs: list[LogEntry] = []
        self.subscribers: list[WebSocket] = []

    async def update(self, **kwargs):
        """Update progress and notify subscribers."""
        pass

    async def log(self, message: str, level: str = "info"):
        """Add log entry."""
        pass
```

#### Task 6.1.4: Results Storage
**File:** `backend/core/storage.py`

```python
class ResultsStorage:
    def __init__(self, base_path: str):
        self.base_path = base_path

    def save_results(self, job_id: str, results: WorkflowResults):
        """Save workflow results to disk."""
        pass

    def load_results(self, job_id: str) -> WorkflowResults:
        """Load workflow results."""
        pass

    def save_outputs(self, job_id: str, outputs: pd.DataFrame):
        """Save outputs DataFrame."""
        pass

    def save_coefficients(self, job_id: str, coefficients: pd.DataFrame):
        """Save coefficients DataFrame."""
        pass

    def save_stats(self, job_id: str, stats: pd.DataFrame):
        """Save stats DataFrame."""
        pass
```

### 6.2 Frontend: Workflow Assembly Components

#### Task 6.2.1: Workflow Assembly Container
**File:** `frontend/src/components/workflow-builder/WorkflowAssembly/WorkflowAssembly.tsx`

```typescript
interface WorkflowAssemblyProps {
  recipes: RecipeConfig[];
  models: ModelConfig[];
  config: WorkflowSetConfig;
  onChange: (config: WorkflowSetConfig) => void;
}

interface WorkflowSetConfig {
  mode: 'cross' | 'individual';
  fitMode: 'standard' | 'nested' | 'global';
  groupColumn: string | null;
  enabledCombinations: Record<string, Record<string, boolean>>;
}
```

#### Task 6.2.2: Workflow Matrix
**File:** `frontend/src/components/workflow-builder/WorkflowAssembly/WorkflowMatrix.tsx`

```typescript
interface WorkflowMatrixProps {
  recipes: RecipeConfig[];
  models: ModelConfig[];
  enabled: Record<string, Record<string, boolean>>;
  onChange: (enabled: Record<string, Record<string, boolean>>) => void;
}
```

**Features:**
- Grid with recipes as rows, models as columns
- Checkbox in each cell
- Row/column select all
- Incompatibility indicators
- Total workflow count

#### Task 6.2.3: Fit Mode Selector
**File:** `frontend/src/components/workflow-builder/WorkflowAssembly/FitModeSelector.tsx`

```typescript
interface FitModeSelectorProps {
  mode: 'standard' | 'nested' | 'global';
  groupColumn: string | null;
  availableGroups: string[];
  onChange: (mode: string, groupColumn: string | null) => void;
}
```

**Options:**
- Standard Fit: Single model per workflow
- Nested Fit: One model per group (panel data)
- Global Fit: All groups pooled

### 6.3 Frontend: Run Configuration Components

#### Task 6.3.1: Run Configuration Container
**File:** `frontend/src/components/workflow-builder/RunConfig/RunConfig.tsx`

```typescript
interface RunConfigProps {
  config: RunConfiguration;
  onChange: (config: RunConfiguration) => void;
  onRun: () => void;
}

interface RunConfiguration {
  cv: CVConfig;
  tuning: TuningConfig;
  metrics: MetricsConfig;
  execution: ExecutionConfig;
}
```

#### Task 6.3.2: CV Configuration Panel
**File:** `frontend/src/components/workflow-builder/RunConfig/CVConfig.tsx`

```typescript
interface CVConfigProps {
  config: CVConfig;
  onChange: (config: CVConfig) => void;
}

interface CVConfig {
  type: 'time_series_cv' | 'vfold_cv' | 'time_series_nested_cv';
  initial?: number;
  assess?: number;
  skip?: number;
  slices?: number;
  cumulative?: boolean;
  v?: number;
}
```

**Features:**
- CV type selector
- Parameter inputs based on type
- Visual CV split preview

#### Task 6.3.3: Tuning Configuration Panel
**File:** `frontend/src/components/workflow-builder/RunConfig/TuningConfig.tsx`

```typescript
interface TuningConfigProps {
  config: TuningConfig;
  onChange: (config: TuningConfig) => void;
}

interface TuningConfig {
  method: 'tune_grid' | 'tune_bayes' | 'tune_race_anova' |
          'tune_race_win_loss' | 'tune_sim_anneal' | 'fit_resamples';
  gridLevels?: number;
  maxIterations?: number;
}
```

#### Task 6.3.4: Metrics Configuration Panel
**File:** `frontend/src/components/workflow-builder/RunConfig/MetricsConfig.tsx`

```typescript
interface MetricsConfigProps {
  config: MetricsConfig;
  onChange: (config: MetricsConfig) => void;
}

interface MetricsConfig {
  primary: string;
  all: string[];
}
```

#### Task 6.3.5: Runtime Estimate Display
**File:** `frontend/src/components/workflow-builder/RunConfig/RuntimeEstimate.tsx`

```typescript
interface RuntimeEstimateProps {
  workflows: number;
  folds: number;
  gridSize: number;
}
```

### 6.4 Frontend: Execution Progress Components

#### Task 6.4.1: Execution Progress Container
**File:** `frontend/src/components/workflow-builder/ExecutionProgress/ExecutionProgress.tsx`

```typescript
interface ExecutionProgressProps {
  jobId: string;
  onComplete: (results: WorkflowResults) => void;
  onCancel: () => void;
}
```

#### Task 6.4.2: WebSocket Hook
**File:** `frontend/src/hooks/useWebSocket.ts`

```typescript
function useWorkflowProgress(jobId: string): {
  status: JobStatus;
  progress: Progress;
  logs: LogEntry[];
  error: Error | null;
}
```

#### Task 6.4.3: Workflow Status List
**File:** `frontend/src/components/workflow-builder/ExecutionProgress/WorkflowStatus.tsx`

```typescript
interface WorkflowStatusProps {
  workflows: WorkflowProgress[];
}

interface WorkflowProgress {
  name: string;
  status: 'pending' | 'running' | 'complete' | 'error';
  metric?: number;
  elapsed?: number;
  currentFold?: number;
  totalFolds?: number;
}
```

#### Task 6.4.4: Live Log Display
**File:** `frontend/src/components/workflow-builder/ExecutionProgress/LiveLog.tsx`

```typescript
interface LiveLogProps {
  logs: LogEntry[];
  autoScroll: boolean;
}
```

### Phase 6 Deliverables Checklist
- [ ] Workflow matrix UI working
- [ ] Fit mode selection working
- [ ] CV configuration complete
- [ ] Tuning method selection
- [ ] Runtime estimation
- [ ] Async workflow execution
- [ ] WebSocket progress updates
- [ ] Progress UI with status
- [ ] Live log display
- [ ] Job cancellation
- [ ] Results storage
- [ ] Integration tests passing

---

## Phase 7: Dashboard - Model Details Tab

**Duration:** Week 6-7
**Goal:** Implement Model Details tab matching Plotly Dash functionality

### 7.1 Backend: Results Endpoints

#### Task 7.1.1: Results Endpoints
**File:** `backend/api/routes/results.py`

```python
@router.get("/{job_id}/outputs")
async def get_outputs(
    job_id: str,
    model: str | None = None,
    group: str | None = None,
    split: str | None = None,
) -> OutputsResponse:
    """Get outputs DataFrame with optional filtering."""
    pass

@router.get("/{job_id}/coefficients")
async def get_coefficients(
    job_id: str,
    model: str | None = None,
) -> CoefficientsResponse:
    """Get coefficients DataFrame."""
    pass

@router.get("/{job_id}/stats")
async def get_stats(
    job_id: str,
    model: str | None = None,
) -> StatsResponse:
    """Get stats DataFrame."""
    pass

@router.get("/{job_id}/models")
async def list_models(job_id: str) -> list[ModelInfo]:
    """List all models in results."""
    pass

@router.get("/{job_id}/groups")
async def list_groups(job_id: str) -> list[str]:
    """List all groups in results."""
    pass
```

### 7.2 Frontend: Model Details Components

#### Task 7.2.1: Model Details Tab Container
**File:** `frontend/src/components/dashboard/ModelDetails/ModelDetailsTab.tsx`

```typescript
interface ModelDetailsTabProps {
  jobId: string;
}
```

**Layout:**
- Top: Grouped Analysis toggle + Filter row
- Left column (width 3): Info cards (Model Info, Metrics, Coefficients, Residual Stats)
- Right column (width 9): Formula, Time Series Plot, Residuals Plot, Dynamic Table

#### Task 7.2.2: Filter Row
**File:** `frontend/src/components/dashboard/ModelDetails/FilterRow.tsx`

```typescript
interface FilterRowProps {
  workflows: string[];
  models: string[];
  groups: string[];
  splits: string[];
  dateRange: [Date, Date];
  selected: FilterSelection;
  onChange: (selection: FilterSelection) => void;
}
```

#### Task 7.2.3: Model Info Card
**File:** `frontend/src/components/dashboard/ModelDetails/ModelInfoCard.tsx`

```typescript
interface ModelInfoCardProps {
  model: string;
  workflow: string;
  group: string | null;
  trainDates: [string, string];
  testDates: [string, string];
}
```

#### Task 7.2.4: Metrics Card
**File:** `frontend/src/components/dashboard/ModelDetails/MetricsCard.tsx`

```typescript
interface MetricsCardProps {
  stats: StatsData;
  split: 'train' | 'test' | 'both';
}
```

**Display:**
- Table with metrics (RMSE, MAE, SMAPE, R²)
- Train vs Test columns
- Conditional formatting (green/red)

#### Task 7.2.5: Coefficients Card
**File:** `frontend/src/components/dashboard/ModelDetails/CoefficientsCard.tsx`

```typescript
interface CoefficientsCardProps {
  coefficients: CoefficientData[];
}
```

**Display:**
- Scrollable table
- Columns: Variable, Estimate, Std Error, P-Value, VIF
- Significance stars
- VIF color coding

#### Task 7.2.6: Residual Stats Card (Traffic Lights)
**File:** `frontend/src/components/dashboard/ModelDetails/ResidualStatsCard.tsx`

```typescript
interface ResidualStatsCardProps {
  stats: ResidualStats;
}

interface ResidualStats {
  durbinWatson: { value: number; status: 'pass' | 'warn' | 'fail' };
  ljungBox: { value: number; status: 'pass' | 'warn' | 'fail' };
  archLM: { value: number; status: 'pass' | 'warn' | 'fail' };
  shapiroWilk: { value: number; status: 'pass' | 'warn' | 'fail' };
  maxVIF: { value: number; status: 'pass' | 'warn' | 'fail' };
  maxPValue: { value: number; status: 'pass' | 'warn' | 'fail' };
}
```

**Display:**
- Traffic light icons (🟢 🟡 🔴)
- Test name and value

### 7.3 Frontend: Charts Components

#### Task 7.3.1: Plotly Theme Configuration
**File:** `frontend/src/components/charts/theme.ts`

```typescript
export const emeraldDarkTheme: Partial<Plotly.Layout> = {
  paper_bgcolor: '#0f172a',
  plot_bgcolor: '#1e293b',
  font: { color: '#e2e8f0', family: 'Inter, sans-serif' },
  xaxis: {
    gridcolor: '#334155',
    linecolor: '#475569',
    tickcolor: '#94a3b8',
  },
  yaxis: {
    gridcolor: '#334155',
    linecolor: '#475569',
    tickcolor: '#94a3b8',
  },
  legend: {
    bgcolor: 'rgba(30, 41, 59, 0.8)',
    bordercolor: '#334155',
  },
  colorway: ['#10b981', '#f59e0b', '#3b82f6', '#ef4444', '#8b5cf6'],
};

export const emeraldLightTheme: Partial<Plotly.Layout> = {
  // Light theme configuration
};
```

#### Task 7.3.2: Base Plotly Chart Component
**File:** `frontend/src/components/charts/PlotlyChart.tsx`

```typescript
interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  onHover?: (event: Plotly.PlotHoverEvent) => void;
  onClick?: (event: Plotly.PlotMouseEvent) => void;
}
```

#### Task 7.3.3: Time Series Chart
**File:** `frontend/src/components/dashboard/ModelDetails/TimeSeriesPlot.tsx`

```typescript
interface TimeSeriesPlotProps {
  outputs: OutputData[];
  aggregation: 'D' | 'W' | 'M' | 'Q' | 'Y' | 'ML' | 'S';
  showActuals: boolean;
  showFitted: boolean;
  showForecast: boolean;
  showConfidenceInterval?: boolean;
}
```

**Features:**
- Multiple series (Actuals, Fitted, Forecast)
- Aggregation support
- Split indicator (train/test vertical line)
- Zoom, pan, download
- Responsive sizing

#### Task 7.3.4: Residuals Plot
**File:** `frontend/src/components/dashboard/ModelDetails/ResidualsPlot.tsx`

```typescript
interface ResidualsPlotProps {
  outputs: OutputData[];
  aggregation: 'D' | 'W' | 'M' | 'Q' | 'Y' | 'ML' | 'S';
}
```

#### Task 7.3.5: Dynamic Table
**File:** `frontend/src/components/dashboard/ModelDetails/DynamicTable.tsx`

```typescript
interface DynamicTableProps {
  outputs: OutputData[];
  aggregation: 'D' | 'W' | 'M' | 'Q' | 'Y' | 'ML' | 'S';
  metric: 'rmse' | 'mae' | 'mape' | 'smape' | 'rsq' | 'mda';
  format: 'wide' | 'long';
}
```

### 7.4 State Management

#### Task 7.4.1: Dashboard Store
**File:** `frontend/src/store/dashboardStore.ts`

```typescript
interface DashboardState {
  jobId: string | null;
  activeTab: 'details' | 'comparison' | 'eda';

  // Filters
  selectedWorkflow: string | null;
  selectedModel: string | null;
  selectedGroup: string | null;
  selectedSplit: string | null;
  dateRange: [Date, Date] | null;

  // Aggregation
  plotAggregation: AggregationType;
  tableAggregation: AggregationType;

  // UI state
  groupedAnalysis: boolean;

  // Actions
  setJobId: (id: string) => void;
  setActiveTab: (tab: string) => void;
  setFilters: (filters: Partial<FilterState>) => void;
  setAggregation: (type: 'plot' | 'table', agg: AggregationType) => void;
  setGroupedAnalysis: (enabled: boolean) => void;
}
```

### Phase 7 Deliverables Checklist
- [ ] Results endpoints working
- [ ] Filter row with all dropdowns
- [ ] Model Info card
- [ ] Metrics card with train/test
- [ ] Coefficients table
- [ ] Residual stats traffic lights
- [ ] Time series plot with aggregation
- [ ] Residuals plot
- [ ] Dynamic data table
- [ ] Dynamic metrics table
- [ ] Theme toggle affecting charts
- [ ] Integration tests passing

---

## Phase 8: Dashboard - Model Comparison Tab

**Duration:** Week 7-9
**Goal:** Implement Model Comparison tab with all analysis features

### 8.1 Backend: Comparison Endpoints

#### Task 8.1.1: Comparison Endpoints
**File:** `backend/api/routes/results.py`

```python
@router.get("/{job_id}/summary")
async def get_summary_stats(
    job_id: str,
    models: list[str] | None = None,
) -> SummaryStatsResponse:
    """Get summary statistics for model comparison."""
    pass

@router.get("/{job_id}/metrics/{model}")
async def get_model_metrics(
    job_id: str,
    model: str,
    aggregation: list[str],
) -> MetricsByAggregationResponse:
    """Get metrics by aggregation level."""
    pass

@router.get("/{job_id}/shap/{model}")
async def get_shap_values(
    job_id: str,
    model: str,
    group: str | None = None,
) -> SHAPResponse:
    """Get SHAP values for a model."""
    pass

@router.get("/{job_id}/pdp/{model}")
async def get_pdp_data(
    job_id: str,
    model: str,
    variable: str,
    group: str | None = None,
) -> PDPResponse:
    """Get partial dependence plot data."""
    pass
```

### 8.2 Frontend: Model Comparison Components

#### Task 8.2.1: Model Comparison Tab Container
**File:** `frontend/src/components/dashboard/ModelComparison/ModelComparisonTab.tsx`

**Sections:**
1. Presets & Controls row
2. Filter row
3. Plot Date Aggregation
4. Comparison plots (Time Series, Residuals)
5. Model Selection panel
6. Summary Statistics table
7. Metrics by Aggregation table
8. Model Analysis panel
9. Advanced panels (collapsible)

#### Task 8.2.2: Preset Selector
**File:** `frontend/src/components/dashboard/ModelComparison/PresetSelector.tsx`

```typescript
const PRESETS = [
  { id: 'top5_test_smape', label: 'Top 5 by Test SMAPE' },
  { id: 'top5_test_rsq', label: 'Top 5 by Test R²' },
  { id: 'top10_test_smape', label: 'Top 10 by Test SMAPE' },
  { id: 'best_dw', label: 'Best Durbin-Watson' },
  { id: 'low_pvalue', label: 'Low P-Value Models' },
];
```

#### Task 8.2.3: Metric Slicers
**File:** `frontend/src/components/dashboard/ModelComparison/MetricSlicers.tsx`

```typescript
interface MetricSlicersProps {
  metrics: string[];
  bounds: Record<string, [number, number]>;
  values: Record<string, [number, number]>;
  onChange: (metric: string, range: [number, number]) => void;
}
```

**Features:**
- Mini histogram per metric
- Range slider
- Auto-filter models

#### Task 8.2.4: Variable Filter Panel
**File:** `frontend/src/components/dashboard/ModelComparison/VariableFilter.tsx`

```typescript
interface VariableFilterProps {
  variables: string[];
  variableCounts: Record<string, number>;
  includeVars: string[];
  excludeVars: string[];
  includeLogic: 'ANY' | 'ALL';
  onChange: (include: string[], exclude: string[], logic: 'ANY' | 'ALL') => void;
}
```

#### Task 8.2.5: Summary Statistics Table
**File:** `frontend/src/components/dashboard/ModelComparison/SummaryStats.tsx`

```typescript
interface SummaryStatsProps {
  data: SummaryStatsData[];
  selectedRows: number[];
  onSelectionChange: (indices: number[]) => void;
  showFormula: boolean;
  showParams: boolean;
  showResidualStats: boolean;
  decimals: number;
}
```

**Features:**
- Row selection
- Sortable columns
- Conditional formatting (best/worst highlighting)
- Formula tooltip
- Export to CSV

#### Task 8.2.6: Comparison Time Series Plot
**File:** `frontend/src/components/dashboard/ModelComparison/ComparisonPlot.tsx`

```typescript
interface ComparisonPlotProps {
  outputs: OutputData[];
  selectedModels: string[];
  aggregation: string[];
  showActuals: boolean;
}
```

**Features:**
- Multiple model traces
- Actuals as reference
- Legend with model names
- Aggregation support

#### Task 8.2.7: Model Analysis Panel
**File:** `frontend/src/components/dashboard/ModelComparison/ModelAnalysis/ModelAnalysisPanel.tsx`

**Views (button group):**
- Actual vs Fitted
- Resid vs Fitted
- ACF/PACF
- Residual Diagnostics
- Scatterplot
- Partial Residuals
- SHAP Summary
- SHAP Temporal
- PDP

#### Task 8.2.8: SHAP Summary Plot
**File:** `frontend/src/components/dashboard/ModelComparison/ModelAnalysis/SHAPSummary.tsx`

```typescript
interface SHAPSummaryProps {
  shapValues: SHAPData;
  maxFeatures?: number;
}
```

#### Task 8.2.9: PDP Plot
**File:** `frontend/src/components/dashboard/ModelComparison/ModelAnalysis/PDPPlot.tsx`

```typescript
interface PDPPlotProps {
  pdpData: PDPData;
  variable: string;
  showICE?: boolean;
}
```

#### Task 8.2.10: Model Ranking Panel
**File:** `frontend/src/components/dashboard/ModelComparison/AdvancedPanels/ModelRanking.tsx`

```typescript
interface ModelRankingProps {
  models: string[];
  metrics: MetricData[];
  weights: Record<string, number>;
  onWeightChange: (metric: string, weight: number) => void;
}
```

### Phase 8 Deliverables Checklist
- [ ] All filter controls working
- [ ] Preset selection
- [ ] Metric slicers with histograms
- [ ] Variable filter panel
- [ ] Summary statistics table
- [ ] Row selection and actions
- [ ] Metrics by aggregation table
- [ ] Comparison time series plot
- [ ] Comparison residuals plot
- [ ] Model Analysis panel with all views
- [ ] SHAP integration
- [ ] PDP integration
- [ ] Model ranking panel
- [ ] Quick compare panel
- [ ] Variables panel
- [ ] Export functionality
- [ ] Integration tests passing

---

## Phase 9: Dashboard - EDA Tab & Polish

**Duration:** Week 9-10
**Goal:** Implement EDA tab and polish all features

### 9.1 Frontend: EDA Components

#### Task 9.1.1: EDA Tab Container
**File:** `frontend/src/components/dashboard/EDA/EDATab.tsx`

**Sections:**
1. Data Summary
2. Distribution Plots
3. Correlation Matrix
4. Scatter Matrix
5. Time Series Decomposition

#### Task 9.1.2: Data Summary Card
**File:** `frontend/src/components/dashboard/EDA/DataSummary.tsx`

```typescript
interface DataSummaryProps {
  rowCount: number;
  columnCount: number;
  numericCount: number;
  categoricalCount: number;
  missingCount: number;
}
```

#### Task 9.1.3: Distribution Plot
**File:** `frontend/src/components/dashboard/EDA/DistributionPlot.tsx`

```typescript
interface DistributionPlotProps {
  variable: string;
  data: number[];
  showBoxplot?: boolean;
  showKDE?: boolean;
}
```

#### Task 9.1.4: Correlation Matrix
**File:** `frontend/src/components/dashboard/EDA/CorrelationMatrix.tsx`

```typescript
interface CorrelationMatrixProps {
  variables: string[];
  correlations: number[][];
  method: 'pearson' | 'spearman';
}
```

#### Task 9.1.5: Scatter Matrix
**File:** `frontend/src/components/dashboard/EDA/ScatterMatrix.tsx`

```typescript
interface ScatterMatrixProps {
  variables: string[];
  data: Record<string, number[]>;
  colorBy?: string;
}
```

#### Task 9.1.6: Time Series Decomposition
**File:** `frontend/src/components/dashboard/EDA/TimeSeriesDecomposition.tsx`

```typescript
interface TimeSeriesDecompositionProps {
  variable: string;
  data: TimeSeriesData;
  period?: number;
}
```

### 9.2 Polish & Optimization

#### Task 9.2.1: Responsive Design
- Test all components at various breakpoints
- Mobile-friendly navigation
- Collapsible panels on small screens

#### Task 9.2.2: Performance Optimization
- React.memo for expensive components
- useMemo/useCallback optimization
- Virtual scrolling for large tables
- Chart data downsampling
- API response caching

#### Task 9.2.3: Accessibility
- ARIA labels on all interactive elements
- Keyboard navigation
- Screen reader testing
- Color contrast verification
- Focus management

#### Task 9.2.4: Error Handling
- API error boundaries
- Graceful degradation
- User-friendly error messages
- Retry mechanisms

#### Task 9.2.5: Loading States
- Skeleton loaders
- Progressive data loading
- Optimistic updates

### Phase 9 Deliverables Checklist
- [ ] EDA Data Summary
- [ ] Distribution plots
- [ ] Correlation matrix
- [ ] Scatter matrix
- [ ] Time series decomposition
- [ ] Responsive at all breakpoints
- [ ] Performance optimized
- [ ] Accessibility compliant
- [ ] Error handling complete
- [ ] Loading states polished

---

## Phase 10: Testing & Documentation

**Duration:** Week 10-12
**Goal:** Comprehensive testing and documentation

### 10.1 Frontend Testing

#### Task 10.1.1: Unit Tests
**Location:** `frontend/src/**/*.test.tsx`

```typescript
// Example: Button.test.tsx
describe('Button', () => {
  it('renders with primary variant', () => {});
  it('shows loading spinner when loading', () => {});
  it('is disabled when disabled prop is true', () => {});
  it('calls onClick when clicked', () => {});
});
```

**Coverage targets:**
- UI components: 90%
- Hooks: 85%
- Utils: 95%
- Store: 80%

#### Task 10.1.2: Integration Tests
**Location:** `frontend/src/__tests__/integration/`

```typescript
// Example: WorkflowBuilder.integration.test.tsx
describe('Workflow Builder Integration', () => {
  it('uploads file and shows preview', async () => {});
  it('adds recipe steps via drag and drop', async () => {});
  it('configures model with tune parameters', async () => {});
  it('runs workflow and shows progress', async () => {});
});
```

#### Task 10.1.3: E2E Tests
**Location:** `frontend/e2e/`
**Framework:** Playwright

```typescript
// Example: dashboard.spec.ts
test('complete workflow from upload to dashboard', async ({ page }) => {
  // Upload data
  // Configure recipe
  // Add models
  // Run workflow
  // Verify dashboard displays results
});
```

### 10.2 Backend Testing

#### Task 10.2.1: Unit Tests
**Location:** `backend/tests/`

```python
# Example: test_recipe_service.py
class TestRecipeService:
    def test_validate_recipe_valid(self):
        pass

    def test_validate_recipe_invalid_step(self):
        pass

    def test_build_recipe_from_config(self):
        pass
```

#### Task 10.2.2: Integration Tests
```python
# Example: test_workflow_execution.py
class TestWorkflowExecution:
    async def test_full_workflow_execution(self):
        # Upload data
        # Create workflow config
        # Execute workflow
        # Verify results
        pass
```

#### Task 10.2.3: API Tests
```python
# Example: test_api_endpoints.py
class TestDataEndpoints:
    async def test_upload_csv(self, client):
        pass

    async def test_upload_invalid_file(self, client):
        pass
```

### 10.3 Documentation

#### Task 10.3.1: User Documentation
**Location:** `docs/user-guide/`

- Getting Started
- Data Upload Guide
- Recipe Builder Guide
- Model Configuration Guide
- Running Workflows
- Dashboard Overview
- Model Details Tab
- Model Comparison Tab
- EDA Tab

#### Task 10.3.2: API Documentation
**Location:** Auto-generated from FastAPI

- OpenAPI/Swagger UI at `/docs`
- ReDoc at `/redoc`

#### Task 10.3.3: Developer Documentation
**Location:** `docs/developer/`

- Architecture Overview
- Component Library
- State Management
- API Integration
- Testing Guide
- Contributing Guide

#### Task 10.3.4: Deployment Documentation
**Location:** `docs/deployment/`

- Docker Setup
- Production Configuration
- Environment Variables
- Monitoring Setup

### Phase 10 Deliverables Checklist
- [ ] Frontend unit tests (90% coverage)
- [ ] Frontend integration tests
- [ ] E2E tests with Playwright
- [ ] Backend unit tests
- [ ] Backend integration tests
- [ ] API documentation
- [ ] User documentation
- [ ] Developer documentation
- [ ] Deployment documentation

---

## Milestone Summary

| Phase | Duration | Key Deliverable |
|-------|----------|-----------------|
| 1 | Week 1 | Project setup, theme system |
| 2 | Week 1-2 | UI component library |
| 3 | Week 2-3 | Data upload & preview |
| 4 | Week 3-4 | Recipe builder |
| 5 | Week 4-5 | Model builder |
| 6 | Week 5-6 | Workflow execution |
| 7 | Week 6-7 | Model Details tab |
| 8 | Week 7-9 | Model Comparison tab |
| 9 | Week 9-10 | EDA tab & polish |
| 10 | Week 10-12 | Testing & documentation |

---

## Risk Mitigation

### Technical Risks

| Risk | Mitigation |
|------|------------|
| Large data performance | Implement data pagination, virtual scrolling, chart downsampling |
| WebSocket reliability | Add reconnection logic, fallback to polling |
| Cross-browser compatibility | Test on Chrome, Firefox, Safari, Edge early |
| py-tidymodels integration | Create abstraction layer, handle version differences |

### Schedule Risks

| Risk | Mitigation |
|------|------------|
| Scope creep | Strict phase deliverables, MVP first |
| Integration delays | Parallel frontend/backend development with mocked APIs |
| Testing gaps | TDD approach, test coverage requirements per phase |

---

## Success Criteria

### Functional Requirements
- [ ] Users can upload CSV/Parquet files
- [ ] Users can build recipes with 80+ steps
- [ ] Users can configure 32+ model types
- [ ] Users can create workflow sets with cross-product
- [ ] Workflow execution completes with progress tracking
- [ ] Dashboard displays all results matching Plotly Dash
- [ ] Theme toggle works throughout application

### Non-Functional Requirements
- [ ] Page load time < 3 seconds
- [ ] Chart render time < 500ms
- [ ] API response time < 1 second
- [ ] Supports 100+ models in comparison view
- [ ] Works on Chrome, Firefox, Safari, Edge
- [ ] WCAG 2.1 AA compliance

### Quality Requirements
- [ ] Test coverage > 80%
- [ ] No critical security vulnerabilities
- [ ] Documentation complete
- [ ] Code review completed for all PRs
