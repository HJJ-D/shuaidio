type ClockPanelProps = {
  time: string;
  date: Date;
  channel: string;
  signal: number;
};

export function ClockPanel({ time, date, channel, signal }: ClockPanelProps) {
  const [hh, mm] = time.split(":");

  const day = date
    .toLocaleDateString("en-US", { weekday: "long" })
    .toUpperCase();
  const sub = date
    .toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
      year: "numeric",
    })
    .toUpperCase();

  return (
    <div className="radio-clock px-[26px] pt-[22px] pb-5">
      <div className="clock-numerals">
        {hh}
        <span className="colon-blink">:</span>
        {mm}
      </div>

      <div className="radio-date mt-[14px] font-pixel text-ink-soft">
        <span className="text-[28px] tracking-[4px]">{day}</span>
        <span className="block text-[18px] tracking-[5px] text-ink-faded mt-0.5">
          {sub}
        </span>
      </div>

      <div className="radio-signal mt-4 flex items-center gap-2.5 font-mono text-[10px] tracking-[3px] text-ink-faded">
        <span>BROADCASTING · CH {channel}</span>
        <span className="flex-1 h-px bg-rule" />
        <span>SIG {Math.round(signal)}%</span>
      </div>
    </div>
  );
}
