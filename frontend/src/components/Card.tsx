import type { PropsWithChildren } from 'react';
import { clsx } from 'clsx';

export function Card({ children, className }: PropsWithChildren<{ className?: string }>) {
  return (
    <div className={clsx('rounded-lg border border-slate-800 bg-slate-900/60 p-4', className)}>
      {children}
    </div>
  );
}
