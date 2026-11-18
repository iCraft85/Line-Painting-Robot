# Serial Protocol

Template. Fill in as the firmware is written.

## Link Settings

| Setting | Value |
|---|---|
| Baud rate | TBD |
| Framing | TBD |
| Checksum | TBD |
| Byte order | TBD |

## Pi to MCU

| Message | Fields | Notes |
|---|---|---|
| command | left_wheel_target, right_wheel_target, spray_enabled | Sent every control cycle |
| stop | none | Stops motors and spray immediately |

## MCU to Pi

| Message | Fields | Notes |
|---|---|---|
| encoders | t, left_count, right_count | Rate TBD |
| status | state, fault code | Fault codes TBD |

## Safety

If no command arrives within `command_timeout` (config/hardware.yaml), the MCU stops the motors and disables the spray.
