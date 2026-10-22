# F1 Fruit Fly

<!-- impeccable:product-schema 1 -->

## Platform

Desktop Python/Pygame application, initially Windows. This is a desktop simulation, not a web
or mobile surface; the skill's mobile/web platform classifications do not describe it.

## Users and purpose

The author drives and trains a controller based on real fly connectivity to complete a timed
Shanghai lap. Portfolio visitors watch a video or download the Python project. The project is
a funny, understandable demonstration, not a whole-brain research simulation.

## Confirmed constraints

Local CPU-first execution; i5-12600KF, 32 GB RAM, RX 7600 XT. Use the existing Python stack.
Preserve real fly wiring, a recognizable traced Shanghai layout, simplified 2D vehicle physics,
numerical sensors, keyboard driving, and later assisted RL. See PLAN.md for checkpoint gates.

## Display commitment

The user supplied docs/references/display-layout.png: larger simulation on the left, information
and live graphs on a dark right sidebar. Preserve this composition. Current work adds the
manual-driving surface; neural activity belongs to later actual policy driving.

## Evidence

Checkpoint 1 provides a verified 256-neuron graph and synthetic controller diagnostics. No
trained driving policy exists yet. Display only actual simulation state and measured telemetry.
