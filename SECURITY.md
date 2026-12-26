# Security

`vlsr ui` is meant for your own machine. It listens on 127.0.0.1, answers only to localhost, an IP address or a name in `VLSR_ALLOWED_HOSTS`, and refuses requests that a browser says come from another site. It has no login: do not put it on a network without one. For a public server set `VLSR_HOSTED=1`, which refuses files, presets and chip files of visitors.

To report a problem, use **Report a vulnerability** on the repository's Security tab. If that is not there, open an issue that says you have found one, without the details.
