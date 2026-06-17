import type { HTMLAttributes, ReactNode } from "react";

type PaperBackgroundProps = HTMLAttributes<HTMLDivElement> & {
  children?: ReactNode;
};

export function PaperBackground({
  children,
  className,
  ...rest
}: PaperBackgroundProps) {
  return (
    <div
      {...rest}
      className={["paper-bg", className].filter(Boolean).join(" ")}
    >
      {children}
    </div>
  );
}
