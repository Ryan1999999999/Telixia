import Image from "next/image";

interface Props {
  size?: number;
  className?: string;
  withWordmark?: boolean;
}

/**
 * Brand mark: the Orange logo (file provided by the project, public/orange-logo.png) followed by
 * the Telixia wordmark. Same image in light and dark themes.
 */
export function TelixiaLogo({ size = 28, className = "", withWordmark = false }: Props) {
  const mark = (
    <Image
      src="/orange-logo.png"
      alt={withWordmark ? "" : "Orange"}
      width={size}
      height={size}
      priority
      className="shrink-0 select-none"
      style={{ width: size, height: size }}
    />
  );
  if (!withWordmark) return <span className={`inline-flex ${className}`}>{mark}</span>;
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      {mark}
      <span className="text-[17px] font-semibold tracking-tight text-fg">Telixia</span>
    </span>
  );
}
