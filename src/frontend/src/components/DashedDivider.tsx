import type { HTMLAttributes } from "react";

type DashedDividerProps = HTMLAttributes<HTMLDivElement> & {
  orientation?: "horizontal" | "vertical";
  /** "dense" = 3px dash / 3px gap (default for horizontal);
   *  "sparse" = 4px dash / 5px gap (default for vertical). */
  density?: "dense" | "sparse";
};

export function DashedDivider({
  orientation = "horizontal",
  density,
  className,
  role,
  ...rest
}: DashedDividerProps) {
  const isHorizontal = orientation === "horizontal";
  const base = isHorizontal ? "divider-h" : "divider-v";

  // Defaults: horizontal=dense, vertical=sparse. Only add a modifier
  // class when the caller asks for the non-default density.
  let modifier = "";
  if (density === "sparse" && isHorizontal) modifier = "sparse";
  if (density === "dense" && !isHorizontal) modifier = "dense";

  return (
    <div
      role={role ?? "separator"}
      aria-orientation={orientation}
      {...rest}
      className={[base, modifier, className].filter(Boolean).join(" ")}
    />
  );
}
