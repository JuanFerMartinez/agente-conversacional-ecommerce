"""Public package exports for the e-commerce conversational agent."""

from .agent import create_agent
from .auth import authenticate_user_input
from .rag import recuperar_politica
from .response import generar_respuesta_final
from .router import route_intent
from .tools import (
    filtrar_pedidos_por_estado,
    filtrar_promociones_por_categoria,
    filtrar_promociones_por_marca,
    obtener_ultimo_pedido_cliente,
    obtener_cliente_por_dni,
    obtener_detalle_pedido,
    obtener_estado_pedido,
    obtener_pedidos_por_cliente,
    obtener_promociones_activas,
    obtener_stock_por_categoria,
    obtener_stock_por_marca,
    obtener_stock_por_producto,
    resolver_categoria_o_marca_desde_query,
    resumir_pedidos,
)
