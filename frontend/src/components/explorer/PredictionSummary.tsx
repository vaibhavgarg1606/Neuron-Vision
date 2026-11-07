import type { AnalysisPrediction } from '@/lib/api/analyses';

interface PredictionSummaryProps {
    prediction: AnalysisPrediction | null;
    error: string | null;
    busy: boolean;
}

/** Top predictions of the current analysis (top 5). */
export default function PredictionSummary({ prediction, error, busy }: PredictionSummaryProps) {
    if (!prediction) {
        return (
            <div className="text-center text-sm text-gray-500" role={error ? 'alert' : undefined}>
                {error ? <span className="text-red-300">{error}</span> : busy ? 'Analyzing...' : 'No prediction yet.'}
            </div>
        );
    }
    const [top, ...rest] = prediction.probabilities.slice(0, 5);
    return (
        <div className="space-y-3" data-testid="prediction">
            <div className="rounded-2xl border border-white/10 bg-[#1A1D24] p-4">
                <div className="flex items-end justify-between">
                    <span className="text-lg font-bold text-white">{top.label}</span>
                    <span className="font-mono text-lg font-bold text-cyan-400">{(top.score * 100).toFixed(1)}%</span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-gray-700/50">
                    <div className="h-full rounded-full bg-cyan-400 shadow-[0_0_10px_rgba(34,211,238,0.5)] transition-all duration-500" style={{ width: `${top.score * 100}%` }} />
                </div>
            </div>
            <ul className="space-y-2 px-1">
                {rest.map((p) => (
                    <li key={p.class_idx} className="space-y-1">
                        <div className="flex justify-between text-xs text-gray-400">
                            <span className="truncate pr-2">{p.label}</span>
                            <span className="font-mono">{(p.score * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-1 overflow-hidden rounded-full bg-gray-800">
                            <div className="h-full rounded-full bg-gray-500" style={{ width: `${p.score * 100}%` }} />
                        </div>
                    </li>
                ))}
            </ul>
        </div>
    );
}
