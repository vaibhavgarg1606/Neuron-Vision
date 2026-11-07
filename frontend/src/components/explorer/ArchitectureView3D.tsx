'use client';

import { Suspense, useMemo, useRef, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Html, OrbitControls, PerspectiveCamera, useTexture } from '@react-three/drei';
import * as THREE from 'three';
import type { Architecture } from '@/lib/api/analyses';
import type { LayerLoadState } from '@/lib/analysis/analysis-controller';
import { formatShape } from './ArchitectureView2D';
import { layoutLayers, type Layer3D } from '@/lib/explorer/layer-layout';

const SPACING = 1.5;
const PLANE_GAP = 0.07;

function Plane({ layer, index, url, selected }: { layer: Layer3D; index: number; url?: string; selected: boolean }) {
    const z = (index - (layer.planes - 1) / 2) * PLANE_GAP;
    return (
        <mesh position={[0, 0, z]}>
            <planeGeometry args={[layer.width, layer.height]} />
            {url ? (
                <TexturedMaterial url={url} />
            ) : (
                <meshBasicMaterial color={selected ? '#22d3ee' : '#38bdf8'} transparent opacity={selected ? 0.22 : 0.1} side={THREE.DoubleSide} />
            )}
        </mesh>
    );
}

function TexturedMaterial({ url }: { url: string }) {
    const texture = useTexture(url);
    return <meshBasicMaterial map={texture} transparent opacity={0.95} side={THREE.DoubleSide} />;
}

function LayerSlab({
    layer, x, selected, state, onSelect,
}: { layer: Layer3D; x: number; selected: boolean; state: LayerLoadState | undefined; onSelect: () => void }) {
    const [hovered, setHovered] = useState(false);
    const depth = Math.max(layer.planes - 1, 0) * PLANE_GAP + 0.02;
    const edges = useMemo(() => new THREE.EdgesGeometry(new THREE.BoxGeometry(layer.width, layer.height, depth)), [layer, depth]);
    return (
        <group
            position={[x, 0, 0]}
            scale={selected ? 1.06 : 1}
            onClick={(e) => { e.stopPropagation(); onSelect(); }}
            onPointerOver={(e) => { e.stopPropagation(); setHovered(true); document.body.style.cursor = 'pointer'; }}
            onPointerOut={() => { setHovered(false); document.body.style.cursor = 'auto'; }}
        >
            {Array.from({ length: layer.planes }).map((_, i) => (
                <Plane key={i} layer={layer} index={i} url={state?.urls[i]} selected={selected} />
            ))}
            <lineSegments geometry={edges}>
                <lineBasicMaterial color={selected ? '#22d3ee' : hovered ? '#a5f3fc' : '#475569'} />
            </lineSegments>
            {(selected || hovered) && (
                <Html position={[0, layer.height / 2 + 0.25, 0]} center distanceFactor={14} style={{ pointerEvents: 'none' }}>
                    <div className="whitespace-nowrap rounded-md border border-white/15 bg-black/80 px-2 py-1 text-[11px] text-white">
                        {layer.name} <span className="text-cyan-300">{formatShape(layer.shape)}</span>
                    </div>
                </Html>
            )}
        </group>
    );
}

interface ArchitectureView3DProps {
    architecture: Architecture;
    layerStates: Record<string, LayerLoadState>;
    selectedLayerId: string | null;
    onSelect: (layerId: string) => void;
}

/** The same layers as the 2D view, laid out along X. Loaded feature maps are drawn on the layer's planes. */
export default function ArchitectureView3D({ architecture, layerStates, selectedLayerId, onSelect }: ArchitectureView3DProps) {
    const layers = useMemo(() => layoutLayers(architecture), [architecture]);
    const controls = useRef<React.ComponentRef<typeof OrbitControls>>(null);
    const length = (layers.length - 1) * SPACING;
    const distance = Math.max(7, length * 0.62 + 4);

    return (
        <div className="relative h-full w-full" data-testid="architecture-3d">
            <Canvas dpr={[1, 2]}>
                <PerspectiveCamera makeDefault position={[length * 0.12, 2.2, distance]} fov={42} />
                <OrbitControls ref={controls} makeDefault enableDamping dampingFactor={0.08} target={[0, 0, 0]} maxPolarAngle={Math.PI * 0.8} />
                <Suspense fallback={null}>
                    <group position={[-length / 2, 0, 0]}>
                        {layers.map((layer, i) => (
                            <LayerSlab
                                key={layer.id}
                                layer={layer}
                                x={i * SPACING}
                                selected={layer.id === selectedLayerId}
                                state={layerStates[layer.id]}
                                onSelect={() => onSelect(layer.id)}
                            />
                        ))}
                    </group>
                </Suspense>
            </Canvas>
            <button
                type="button"
                onClick={() => controls.current?.reset()}
                className="absolute right-3 top-3 rounded-full border border-white/15 bg-black/60 px-3 py-1.5 text-xs text-white/80 backdrop-blur transition hover:border-cyan-400/50 hover:text-white"
            >
                Reset camera
            </button>
            <p className="pointer-events-none absolute bottom-3 left-4 text-[11px] text-white/40">
                Drag to rotate · scroll to zoom · click a layer to select it
            </p>
        </div>
    );
}
