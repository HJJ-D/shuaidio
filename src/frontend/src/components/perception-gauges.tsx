import { DashedDivider } from "@/components/DashedDivider";

export type Gauge = {
  name: string;
  valueLabel: string;
  fillPercent: number;
};

type PerceptionGaugesProps = {
  gauges: Gauge[];
  mood: string;
  confidence: number;
};

export function PerceptionGauges({
  gauges,
  mood,
  confidence,
}: PerceptionGaugesProps) {
  return (
    <div className="radio-perception flex flex-col gap-2.5 px-[22px] pt-[18px] pb-4">
      <div className="perception-title mb-1 flex items-center gap-2 font-mono text-[10px] tracking-[3.5px] text-ember-dim">
        <span>PERCEPTION · CLAP-DERIVED</span>
        <DashedDivider className="flex-1" />
      </div>

      {gauges.map((g) => (
        <GaugeRow key={g.name} {...g} />
      ))}

      <div className="perception-vibe mt-1 grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3 border-t border-dashed border-rule px-3 py-2.5">
        <div>
          <div className="mb-0.5 font-mono text-[9px] tracking-[3px] text-ink-faded">
            CURRENT VIBE
          </div>
          <div className="font-typewriter text-[22px] tracking-[2px] text-ember">
            {mood}
          </div>
        </div>
        <div>
          <div className="mb-0.5 text-right font-mono text-[9px] tracking-[3px] text-ink-faded">
            COS.
          </div>
          <div className="text-right font-pixel text-[16px] tracking-[1px] text-ink-faded">
            {confidence.toFixed(2)}
          </div>
        </div>
      </div>
    </div>
  );
}

function GaugeRow({ name, valueLabel, fillPercent }: Gauge) {
  return (
    <div className="gauge-row grid grid-cols-[70px_1fr_50px] items-center gap-2.5 text-[10px] tracking-[2px]">
      <span className="font-mono text-ink-faded">{name}</span>
      <div className="gauge-track">
        <div className="gauge-fill" style={{ width: `${fillPercent}%` }} />
        <div className="gauge-tick t25" />
        <div className="gauge-tick t50" />
        <div className="gauge-tick t75" />
      </div>
      <span className="text-right font-pixel text-[16px] tracking-[1px] text-ink">
        {valueLabel}
      </span>
    </div>
  );
}
