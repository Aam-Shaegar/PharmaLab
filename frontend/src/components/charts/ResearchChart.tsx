import { useEffect, useRef, useState } from "react";
import type * as Plotly from "plotly.js";
import libraryUrl from "plotly.js-dist-min/plotly.min.js?url";
import { ErrorNotice } from "../ui/Feedback";

declare global {
  interface Window {
    Plotly?: typeof Plotly;
  }
}
let loading: Promise<typeof Plotly> | undefined;
function loadPlotly() {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  loading ||= new Promise<typeof Plotly>((resolve, reject) => {
    const script = document.createElement("script");
    script.src = libraryUrl;
    script.async = true;
    script.onload = () =>
      window.Plotly
        ? resolve(window.Plotly)
        : reject(Error("Plotly could not initialize."));
    script.onerror = () => {
      loading = undefined;
      script.remove();
      reject(Error("The chart library could not be loaded."));
    };
    document.head.appendChild(script);
  });
  return loading;
}

export default function ResearchChart({
  title,
  data,
  x,
  y,
}: {
  title: string;
  data: Partial<Plotly.PlotData>[];
  x: string;
  y: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<unknown>();
  const [pending, setPending] = useState(true);
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    let disposed = false;
    let lib: typeof Plotly | undefined;
    async function draw() {
      try {
        lib = await loadPlotly();
        if (disposed || !element) return;
        const css = getComputedStyle(document.documentElement);
        const ink = css.getPropertyValue("--ink").trim(),
          line = css.getPropertyValue("--line").trim();
        const axis = {
          gridcolor: line,
          zerolinecolor: line,
          automargin: true,
          tickfont: { size: 10 },
        };
        await lib.react(
          element,
          data,
          {
            autosize: true,
            height: 340,
            margin: { l: 60, r: 20, b: 55, t: 12 },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            font: { family: "Inter, sans-serif", color: ink },
            colorway: ["#448469", "#b7673c", "#6783b8"],
            xaxis: { ...axis, title: { text: x } },
            yaxis: { ...axis, title: { text: y } },
            showlegend: data.length > 1,
            legend: { orientation: "h", x: 0, y: 1.13 },
            hovermode: "closest",
            dragmode: "zoom",
          },
          {
            responsive: true,
            displaylogo: false,
            modeBarButtonsToRemove: ["lasso2d", "select2d"],
            toImageButtonOptions: { filename: "pharmalab-research" },
          },
        );
        if (!disposed) {
          setPending(false);
          setError(undefined);
        }
      } catch (issue) {
        if (!disposed) {
          setError(issue);
          setPending(false);
        }
      }
    }
    void draw();
    const observer = new MutationObserver(() => void draw());
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
    const resize = new ResizeObserver(() => {
      if (lib && element.clientWidth > 0)
        void Promise.resolve(lib.Plots.resize(element)).catch(() => {});
    });
    resize.observe(element);
    return () => {
      disposed = true;
      observer.disconnect();
      resize.disconnect();
      if (lib) lib.purge(element);
    };
  }, [title, data, x, y]);
  return (
    <div>
      <ErrorNotice error={error} />
      {pending && <p role="status">Loading chart…</p>}
      <div ref={box} role="img" aria-label={title} className="plot" />
    </div>
  );
}
