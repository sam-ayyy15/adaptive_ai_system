import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, ErrorBar, LabelList, Legend, Line, LineChart,
  ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { num, shortDate } from "../lib/format";

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--text-secondary)", fontSize: 11 }, tickLine: false } as const;
const GRID = <CartesianGrid stroke="var(--grid)" strokeDasharray="0" vertical={false} />;
const TOOLTIP = {
  contentStyle: { borderRadius: 8, border: "1px solid var(--border)", fontSize: 12, boxShadow: "0 4px 14px rgba(0,0,0,.08)" },
  labelStyle: { color: "var(--text-secondary)", marginBottom: 4 },
  formatter: (v: unknown) => (typeof v === "number" ? num(v) : String(v)),
};
const CURSOR = { stroke: "var(--axis)", strokeWidth: 1 };
/** Legend text wears the text ink, never the series colour; the swatch carries identity. */
const legendText = (v: unknown) => <span style={{ color: "var(--text-secondary)" }}>{String(v)}</span>;
const LEGEND = { wrapperStyle: { fontSize: 12 }, formatter: legendText };

/** Single time series (title names the series, so no legend). */
export function SeriesChart({ x, y, color = "var(--series-1)", height = 260, name = "value" }: {
  x: string[]; y: (number | null)[]; color?: string; height?: number; name?: string;
}) {
  const data = x.map((t, i) => ({ t, v: y[i] }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        {GRID}
        <XAxis dataKey="t" {...AXIS} tickFormatter={shortDate} minTickGap={40} />
        <YAxis {...AXIS} width={56} tickFormatter={(v) => num(v, 3)} />
        <Tooltip {...TOOLTIP} cursor={CURSOR} />
        <Line dataKey="v" name={name} stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function Histogram({ counts, edges, height = 240, name = "rows" }: {
  counts: number[]; edges: number[]; height?: number; name?: string;
}) {
  const data = counts.map((c, i) => ({ bin: `${num(edges[i], 3)}–${num(edges[i + 1], 3)}`, c }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} barCategoryGap={2} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        {GRID}
        <XAxis dataKey="bin" {...AXIS} minTickGap={30} />
        <YAxis {...AXIS} width={44} />
        <Tooltip {...TOOLTIP} cursor={{ fill: "rgba(0,0,0,.04)" }} />
        <Bar dataKey="c" name={name} fill="var(--series-1)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Hold-out predictions vs. actual values for one model (temporal: lines; tabular: scatter + y=x). */
export function PredVsActual({ x, actual, predicted, color, temporal, height = 300 }: {
  x: (string | number)[]; actual: number[]; predicted: number[]; color: string; temporal: boolean; height?: number;
}) {
  if (temporal) {
    const data = x.map((t, i) => ({ t: String(t), actual: actual[i], predicted: predicted[i] }));
    return (
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          {GRID}
          <XAxis dataKey="t" {...AXIS} tickFormatter={shortDate} minTickGap={40} />
          <YAxis {...AXIS} width={56} tickFormatter={(v) => num(v, 3)} />
          <Tooltip {...TOOLTIP} cursor={CURSOR} />
          <Legend iconType="plainline" {...LEGEND} />
          <Line dataKey="actual" name="Actual" stroke="var(--text-secondary)" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="predicted" name="Predicted" stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    );
  }
  const data = actual.map((a, i) => ({ a, p: predicted[i] }));
  const lo = Math.min(...actual, ...predicted);
  const hi = Math.max(...actual, ...predicted);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ScatterChart margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
        <CartesianGrid stroke="var(--grid)" />
        <XAxis type="number" dataKey="a" name="Actual" domain={[lo, hi]} {...AXIS} tickFormatter={(v) => num(v, 3)}
          label={{ value: "Actual", position: "insideBottom", offset: -8, fill: "var(--text-secondary)", fontSize: 11 }} />
        <YAxis type="number" dataKey="p" name="Predicted" domain={[lo, hi]} {...AXIS} width={56} tickFormatter={(v) => num(v, 3)}
          label={{ value: "Predicted", angle: -90, position: "insideLeft", fill: "var(--text-secondary)", fontSize: 11 }} />
        <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="var(--axis)" strokeDasharray="4 4" />
        <Tooltip {...TOOLTIP} />
        <Scatter data={data} fill={color} stroke="#fff" strokeWidth={1} isAnimationActive={false} shape="circle" />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

/** LSTM training curves with the EarlyStopping best epoch marked. */
export function LossCurve({ loss, valLoss, bestEpoch, height = 240 }: {
  loss: number[]; valLoss: number[]; bestEpoch: number; height?: number;
}) {
  const data = loss.map((l, i) => ({ epoch: i + 1, loss: l, val_loss: valLoss[i] }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        {GRID}
        <XAxis dataKey="epoch" {...AXIS} />
        <YAxis {...AXIS} width={48} tickFormatter={(v) => num(v, 2)} />
        <Tooltip {...TOOLTIP} cursor={CURSOR} labelFormatter={(e) => `Epoch ${e}`} />
        <Legend iconType="plainline" {...LEGEND} />
        <ReferenceLine x={bestEpoch} stroke="var(--text-secondary)" strokeDasharray="4 4"
          label={{ value: `best epoch ${bestEpoch} (checkpoint)`, position: "insideTopRight", fill: "var(--text-secondary)", fontSize: 11 }} />
        <Line dataKey="loss" name="Training loss (MSE, scaled)" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="val_loss" name="Validation loss" stroke="var(--series-2)" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

/** Horizontal bars with direct value labels (labels give relief for low-contrast fills). */
export function HBars({ items, height, format = (v: number) => num(v, 3), domain }: {
  items: { label: string; value: number; color?: string }[]; height?: number; format?: (v: number) => string;
  domain?: [number | "auto" | "dataMin", number | "auto" | "dataMax"];
}) {
  const h = height ?? Math.max(120, items.length * 30 + 30);
  const vals = items.map((i) => i.value);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  // Pad the data range so direct value labels never collide with the axis or the plot edge.
  const dom: [number, number] = [
    typeof domain?.[0] === "number" ? Math.min(domain[0], lo === 0 ? 0 : lo * 1.4) : lo === 0 ? 0 : lo * 1.4,
    typeof domain?.[1] === "number" ? Math.max(domain[1], hi) : hi * 1.12 || 1,
  ];
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={items} layout="vertical" barCategoryGap={6} margin={{ top: 4, right: 56, left: 8, bottom: 0 }}>
        <CartesianGrid stroke="var(--grid)" horizontal={false} />
        <XAxis type="number" {...AXIS} tickFormatter={(v) => format(v)} domain={dom} allowDataOverflow={false} />
        <YAxis type="category" dataKey="label" {...AXIS} width={170} />
        <Tooltip {...TOOLTIP} cursor={{ fill: "rgba(0,0,0,.04)" }} formatter={(v: unknown) => format(Number(v))} />
        <Bar dataKey="value" name="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {items.map((it, i) => <Cell key={i} fill={it.color ?? "var(--series-1)"} />)}
          <LabelList dataKey="value" content={(p: any) => {
            const v = Number(p.value), x = Number(p.x), w = Number(p.width), y = Number(p.y), h = Number(p.height);
            const end = v < 0 ? Math.min(x, x + w) : Math.max(x, x + w);
            return (
              <text x={v < 0 ? end - 4 : end + 4} y={y + h / 2} dy={4} textAnchor={v < 0 ? "end" : "start"}
                fontSize={11} fill="var(--text-primary)">{format(v)}</text>
            );
          }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Recent history + next forecast with its empirical interval. */
export function ForecastChart({ x, y, forecast, height = 280 }: {
  x: string[]; y: number[]; forecast: { t: string; value: number; low?: number; high?: number }; height?: number;
}) {
  const data: any[] = x.map((t, i) => ({ t, history: y[i] }));
  data[data.length - 1] = { ...data[data.length - 1], forecast: y[y.length - 1] };
  const err = forecast.low !== undefined && forecast.high !== undefined
    ? [forecast.value - forecast.low, forecast.high - forecast.value] : undefined;
  data.push({ t: forecast.t, forecast: forecast.value, point: forecast.value, err });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        {GRID}
        <XAxis dataKey="t" {...AXIS} tickFormatter={shortDate} minTickGap={40} />
        <YAxis {...AXIS} width={56} tickFormatter={(v) => num(v, 3)} domain={["auto", "auto"]} />
        <Tooltip {...TOOLTIP} cursor={CURSOR} />
        <Legend iconType="plainline" {...LEGEND} />
        <Line dataKey="history" name="Observed" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="forecast" name="Forecast" stroke="var(--series-2)" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} legendType="plainline" />
        <Scatter dataKey="point" name="Next forecast (90% interval)" fill="var(--series-2)" legendType="circle" isAnimationActive={false}>
          {err && <ErrorBar dataKey="err" width={6} stroke="var(--series-2)" strokeWidth={2} direction="y" />}
        </Scatter>
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/** Fig. 1 — distribution of individual bootstrap-tree predictions, with the averaged final prediction. */
export function TreeSpread({ preds, average, actual, height = 240 }: {
  preds: number[]; average: number; actual: number; height?: number;
}) {
  const lo = Math.min(...preds, actual), hi = Math.max(...preds, actual);
  const bins = 24, w = (hi - lo) / bins || 1;
  const counts = Array.from({ length: bins }, (_, i) => ({ x: lo + (i + 0.5) * w, n: 0 }));
  preds.forEach((p) => { counts[Math.min(bins - 1, Math.floor((p - lo) / w))].n += 1; });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={counts} margin={{ top: 22, right: 16, left: 0, bottom: 0 }} barCategoryGap={2}>
        {GRID}
        <XAxis dataKey="x" type="number" domain={[lo - w, hi + w]} {...AXIS} tickFormatter={(v) => num(v, 3)} />
        <YAxis {...AXIS} width={36} allowDecimals={false} />
        <Tooltip {...TOOLTIP} labelFormatter={(v) => `prediction ≈ ${num(Number(v), 4)}`} />
        <Bar dataKey="n" name="trees" fill="var(--series-1)" radius={[4, 4, 0, 0]} barSize={Math.max(4, 300 / bins)} isAnimationActive={false} />
        <Area dataKey="n" stroke="none" fill="none" isAnimationActive={false} legendType="none" />
        <ReferenceLine x={average} stroke="var(--text-primary)" strokeWidth={2}
          label={{ value: `average = ${num(average)}`, position: "top", fontSize: 11, fill: "var(--text-primary)" }} />
        <ReferenceLine x={actual} stroke="var(--text-secondary)" strokeDasharray="4 4"
          label={{ value: `actual = ${num(actual)}`, position: "insideTopLeft", fontSize: 11, fill: "var(--text-secondary)" }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
