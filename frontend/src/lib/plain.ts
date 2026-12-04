/** Plain-language wording for the simple view: questions instead of dataset ids, everyday model descriptions. */

export interface PlainDataset {
  short: string;      // a few words
  question: string;   // what the prediction answers
  unit: string;       // unit of the predicted value
  digits: number;
  why: string;        // who would use it
}

export const PLAIN: Record<string, PlainDataset> = {
  ilinet_nat: {
    short: "US flu activity", question: "How busy will doctors be with flu next week?",
    unit: "% of doctor visits", digits: 2, why: "Hospitals plan staff, beds and medicine stock 1–2 weeks ahead.",
  },
  diabetes: {
    short: "Diabetes progression", question: "How much will a diabetes patient's condition worsen within a year?",
    unit: "progression score", digits: 0, why: "Doctors can flag patients who need closer follow-up.",
  },
  sp500_vol: {
    short: "US stock-market turbulence", question: "How turbulent will the US stock market be over the next 5 trading days?",
    unit: "% volatility (yearly scale)", digits: 1, why: "Risk teams set trading limits and warn clients before rough periods.",
  },
  nifty_vol: {
    short: "Indian stock-market turbulence", question: "How turbulent will the Indian stock market be over the next 5 trading days?",
    unit: "% volatility (yearly scale)", digits: 1, why: "Risk teams set trading limits and warn clients before rough periods.",
  },
  grid_load_de: {
    short: "German electricity demand", question: "How much electricity will Germany need tomorrow?",
    unit: "GW (daily average)", digits: 1, why: "Grid operators schedule power plants and buy energy a day ahead.",
  },
  appliances_energy: {
    short: "Household appliance energy", question: "How much energy will a household's appliances use in the next hour?",
    unit: "Wh", digits: 0, why: "Smart homes can shift loads to cheaper or greener hours.",
  },
  energy_efficiency: {
    short: "Building heating need", question: "How much heating will a building design need?",
    unit: "kWh/m²", digits: 1, why: "Architects compare designs before anything is built.",
  },
  ames_housing: {
    short: "House prices", question: "What is a fair sale price for this house?",
    unit: "US$", digits: 0, why: "Banks and buyers sanity-check valuations.",
  },
};

export function plainFor(id: string, fallbackName: string, target: string): PlainDataset {
  return PLAIN[id] ?? { short: fallbackName, question: `What will "${target}" be?`, unit: "", digits: 2, why: "" };
}

export const ALGO_PLAIN: Record<string, string> = {
  random_forest: "Many decision trees each make a guess; the answer is their average.",
  gradient_boosting: "Decision trees built one after another, each fixing the previous one's mistakes.",
  linear_regression: "A weighted sum of the inputs: the classic straight-line model.",
  elastic_net: "A straight-line model that deliberately keeps itself simple so it does not over-fit.",
  lstm: "A neural network with memory, designed for sequences over time.",
};

export const GRADE_INFO: Record<string, { tone: "good" | "warning" | "serious"; text: string }> = {
  Excellent: { tone: "good", text: "Follows the real values very closely." },
  Good: { tone: "good", text: "Captures most of the ups and downs." },
  Fair: { tone: "warning", text: "Gets the general direction; individual values can be off." },
  "Hard to predict": { tone: "serious", text: "This quantity is mostly random; treat forecasts as rough." },
};

/** Share of the ups and downs the model explains (R² on unseen data), as a plain percentage. */
export const explained = (r2?: number | null) => (r2 == null ? "—" : `${Math.max(0, Math.round(r2 * 100))}%`);

export function fmtValue(v: number, p: PlainDataset): string {
  if (p.unit === "US$") return `$${Math.round(v).toLocaleString()}`;
  return v.toLocaleString(undefined, { maximumFractionDigits: p.digits, minimumFractionDigits: p.digits });
}

export const GLOSSARY: Record<string, string> = {
  r2: "R² (accuracy score): the share of the ups and downs in the real values that the model explains, measured on data it never saw. 100% = perfect, 0% = no better than always guessing the average.",
  mae: "Average error: on average, how far the prediction is from the real value.",
  percentile: "Percentile: how a value ranks against history. 93rd percentile = higher than 93% of past values.",
  naive: "Simple guess: assume the next value equals the latest one. A useful model must beat this.",
  champion: "Champion: the model currently used for predictions. Older versions are kept and can be restored.",
  cv: "Cross-validation: the model is trained on part of the past and scored on another part, several times, so its score is not luck.",
  range: "Likely range: built from the model's past errors; checked on past cases it was not built from.",
};

/** Same thresholds as the backend /api/summary grade. */
export const gradeOf = (r2?: number | null) =>
  r2 == null ? "Not trained" : r2 >= 0.9 ? "Excellent" : r2 >= 0.7 ? "Good" : r2 >= 0.3 ? "Fair" : "Hard to predict";

/** Readable names for raw column codes shown in the prediction form. */
export const FIELD_LABELS: Record<string, string> = {
  // Ames house prices
  OverallQual: "Overall quality (1–10)", GrLivArea: "Living area (sq ft)", GarageCars: "Garage size (cars)",
  BsmtFinSF1: "Finished basement (sq ft)", TotalBsmtSF: "Total basement (sq ft)", "1stFlrSF": "1st floor (sq ft)",
  "2ndFlrSF": "2nd floor (sq ft)", LotArea: "Plot size (sq ft)", YearBuilt: "Year built", Neighborhood: "Neighbourhood",
  // energy efficiency
  relative_compactness: "Compactness (0.6–1)", overall_height: "Height (m)", glazing_area: "Window share of floor area",
  roof_area: "Roof area (m²)", surface_area: "Surface area (m²)", wall_area: "Wall area (m²)", orientation: "Orientation (2–5)",
  glazing_area_distribution: "Window placement (0–5)",
  // diabetes (scikit-learn: values are standardised)
  age: "Age (scaled)", sex: "Sex", bmi: "Body-mass index (scaled)", bp: "Blood pressure (scaled)",
  s1: "Total cholesterol (scaled)", s2: "LDL cholesterol (scaled)", s3: "HDL cholesterol (scaled)",
  s4: "Cholesterol ratio (scaled)", s5: "Triglycerides, log (scaled)", s6: "Blood sugar (scaled)",
};
