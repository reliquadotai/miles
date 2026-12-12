from miles.utils.args.schema import A, Arg, BaseConfig


class TinkerConfig(BaseConfig):
    tinker_lora_groups: list[str] | None = None

    tinker_server_host: A[str, Arg()] = "0.0.0.0"
    tinker_server_port: A[int, Arg()] = 10613
    tinker_base_model: A[
        str | None,
        Arg(help="Model name advertised by the gateway (default: --hf-checkpoint)"),
    ] = None
    tinker_grad_norm_skip: A[
        float | None,
        Arg(help="Full training: drop an optim_step whose gradient norm is over this (no update, skipped_grad_spike)"),
    ] = None
    tinker_checkpoint_root: A[
        str | None,
        Arg(help="Directory for tinker:// checkpoints (required by serve_tinker.py)"),
    ] = None
    tinker_public_url: A[
        str | None,
        Arg(
            help="URL clients reach the gateway at, e.g. https://gw.example.com/tinker/ behind a TLS or path-prefix "
            "ingress; download URLs are built from it (default: the URL each request arrived at)"
        ),
    ] = None
    tinker_market_url: A[
        str | None,
        Arg(
            help="Reliquary Tinker mode: sample() is served by the miners of this tinker:<base> market (token in "
            "RELIQUARY_TINKER_MARKET_TOKEN, nonce secret in RELIQUARY_TINKER_NONCE_SECRET); the samples are "
            "verified when they come back in a training loss. Needs --tinker-public-url (miners fetch adapters there)"
        ),
    ] = None
    tinker_task_id: A[
        str | None,
        Arg(
            help="Reliquary Tinker mode: the order whose bucket prefix named saves are mirrored to (default: read "
            "from --tinker-market-url, <front>/rl/<task_id>/trainer)"
        ),
    ] = None
