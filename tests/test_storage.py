from app.storage import engine_args


def test_engine_args_bound_the_pool_and_the_statement_timeout():
    args = engine_args(15000)

    assert args["pool_size"] + args["max_overflow"] >= 40
    assert args["pool_timeout"] > 0
    assert args["pool_pre_ping"] is True
    assert args["connect_args"]["connect_timeout"] > 0
    assert args["connect_args"]["options"] == "-c statement_timeout=15000"
