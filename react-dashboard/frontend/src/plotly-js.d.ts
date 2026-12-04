// plotly.js ships no bundled type declarations and @types/plotly.js is not a
// dependency. ModelDetailsTab dynamically imports plotly.js only to call
// `toImage()` for chart capture, so a minimal module declaration is sufficient.
declare module 'plotly.js';
