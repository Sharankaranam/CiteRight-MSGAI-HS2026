import { BarChart } from "echarts/charts";
import { GridComponent, MarkLineComponent } from "echarts/components";
import { init, use } from "echarts/core";
import { SVGRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

use([BarChart, GridComponent, MarkLineComponent, SVGRenderer]);

const NAVY = "#0f1b3d";
const RUST = "#8e2a14";
const MONO = '"Space Mono", monospace';
const ROW = 40;

export interface Bar {
  name: string;
  score: number;
}

/** P(supported) of each checked sentence against the limit of the verifier. */
export default function ScoreChart({ bars, threshold }: { bars: Bar[]; threshold: number }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const chart = init(element, null, { renderer: "svg" });
    chart.setOption({
      animation: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      animationDuration: 700,
      animationEasing: "cubicOut",
      textStyle: { fontFamily: '"Chakra Petch", sans-serif', color: NAVY },
      grid: { left: 8, right: 64, top: 26, bottom: 4, containLabel: true },
      xAxis: {
        type: "value",
        min: 0,
        max: 1,
        interval: 0.25,
        axisLabel: { color: "#535a79", fontSize: 13, fontFamily: MONO },
        splitLine: { lineStyle: { color: "rgba(15,27,61,0.12)" } },
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: bars.map((bar) => bar.name),
        axisTick: { show: false },
        axisLine: { lineStyle: { color: NAVY, width: 1.5 } },
        axisLabel: { color: NAVY, fontSize: 14, fontWeight: 600 },
      },
      series: [
        {
          type: "bar",
          barWidth: 18,
          barMinHeight: 3,
          data: bars.map((bar) => ({
            value: bar.score,
            itemStyle: { color: bar.score >= threshold ? NAVY : RUST },
            label: { color: bar.score >= threshold ? NAVY : RUST },
          })),
          label: {
            show: true,
            position: "right",
            fontFamily: MONO,
            fontWeight: 700,
            fontSize: 15,
            formatter: ({ value }: { value: unknown }) => String(value),
          },
          markLine: {
            silent: true,
            symbol: "none",
            animation: false,
            lineStyle: { color: NAVY, width: 2, type: [5, 4] },
            label: {
              position: "start",
              distance: 6,
              formatter: `limit ${threshold}`,
              color: NAVY,
              fontSize: 14,
              fontWeight: 600,
            },
            data: [[{ xAxis: threshold, y: 22 }, { xAxis: threshold, y: bars.length * ROW + 30 }]],
          },
        },
      ],
    } as Parameters<typeof chart.setOption>[0]);
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(element);
    return () => {
      observer.disconnect();
      chart.dispose();
    };
  }, [bars, threshold]);

  const summary = bars
    .map((bar) => `${bar.name}: ${bar.score}, ${bar.score >= threshold ? "at or above" : "below"} the limit`)
    .join(". ");
  return (
    <div
      aria-label={`P(supported), limit ${threshold}. ${summary}.`}
      ref={ref}
      role="img"
      style={{ height: bars.length * ROW + 60 }}
    />
  );
}
