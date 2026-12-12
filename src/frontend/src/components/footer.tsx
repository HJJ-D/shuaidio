export type FooterProps = {
  version: string;
  runtime: string;
  storage: string;
  seal?: string;
};

export function Footer({ version, runtime, storage, seal }: FooterProps) {
  return (
    <div className="station-footer mt-2 flex justify-between border-t border-dashed border-rule pt-[10px] text-[9px] tracking-[2.5px] text-ink-faded">
      <span>
        {version} · {runtime} · {storage}
      </span>
      {seal ? <span className="text-ember-dim">{seal}</span> : null}
    </div>
  );
}
