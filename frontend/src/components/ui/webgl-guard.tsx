"use client";

import { Component, type ReactNode } from "react";

export class WebGLGuard extends Component<{ children: ReactNode; decorative?: boolean }> {
    state = { supported: null as boolean | null };

    componentDidMount() {
        const context = document.createElement("canvas").getContext("webgl2");
        context?.getExtension("WEBGL_lose_context")?.loseContext();
        this.setState({ supported: !!context });
    }

    render() {
        if (this.state.supported) return this.props.children;
        if (this.state.supported === null || this.props.decorative) return null;
        return (
            <p role="status" className="grid h-full place-items-center p-6 text-center text-sm text-gray-300">
                3D is unavailable. Enable WebGL 2 in your browser to use this view.
            </p>
        );
    }
}
