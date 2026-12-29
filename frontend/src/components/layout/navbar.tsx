"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";
import { Layers } from "lucide-react";

const navItems = [
    { name: "Home", href: "/demo" },
    { name: "Models", href: "/selection" },
];

export function Navbar() {
    const pathname = usePathname();

    return (
        <nav className="sticky top-0 z-50 border-b border-white/10 bg-background/95 backdrop-blur">
            <div className="mx-auto flex h-14 max-w-6xl items-center gap-5 px-4 sm:h-16 sm:gap-8 sm:px-6">
                <Link href="/demo" className="mr-auto flex items-center gap-2 font-semibold tracking-tight">
                    <Layers size={20} /> NeuroVision
                </Link>
                {navItems.map((item) => {
                    const isActive = pathname === item.href || (item.href === "/selection" && pathname.startsWith("/models/"));
                    return (
                        <Link
                            key={item.href}
                            href={item.href}
                            aria-current={isActive ? "page" : undefined}
                            className={cn(
                                "flex h-full items-center border-b-2 text-sm font-medium transition-colors",
                                isActive ? "border-white text-white" : "border-transparent text-white/60 hover:text-white"
                            )}
                        >
                            {item.name}
                        </Link>
                    );
                })}
            </div>
        </nav>
    );
}
